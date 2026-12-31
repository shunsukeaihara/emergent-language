"""Read one saved exploration. Never launch a simulator."""
import csv
import hashlib
import sys
from collections import defaultdict, Counter
from itertools import product
from pathlib import Path
from statistics import mean, stdev

MODELS = """rnn_map_none rnn_independent_none energy_mean_none energy_independent_none
flow_inverse_multi flow_independent_multi rnn_once_none rnn_posterior_none
energy_sample_none energy_coupled_none flow_inverse_fixed flow_inverse_rotate""".split()
EXPERIENCE = [(1, 0), (1, 1), (2, 0)]
FIELDS = 'n first last fast time silent empty unchanged repeated lost turns'.split()


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(path):
    data = defaultdict(list)
    line = ''
    for line in path.read_text().splitlines():
        kind, *values = line.split()
        data[kind].append(values)
    require(data['config'] == [path.stem.split('_')] and len(data['end']) == 1
            and line.startswith('end '), path)
    return data


def compare(a, b):
    for kind in ('config', 'round', 'agent', 'eval', 'distance'):
        require(a[kind] == b[kind], kind)
    require(a['end'][0][:2] == b['end'][0][:2], 'outcome')
    for kind in ('cost', 'length'):
        require([v[:1]+v[2:] if kind == 'cost' else v[:3] for v in a[kind]] ==
                [v[:1]+v[2:] if kind == 'cost' else v[:3] for v in b[kind]], kind)


def write(name, rows):
    with open(name, 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def collect(root, reference=None):
    for line in (root/'version').read_text().splitlines():
        digest, file = line.split()
        require(hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file)
    results, directions, agents, lengths = [], [], [], []
    for model, n, (dialogs, solo) in product(MODELS, (2, 3), EXPERIENCE):
        failures = 0
        for seed in range(100, 130):
            key = f'{model}_1_{n}_{dialogs}_{solo}_{seed}'
            path = root/(key+'.txt')
            data = read(path)
            if reference:
                compare(data, read(reference/path.name))
            outcome, params, cpu = data['end'][0]
            rounds, trials, time, alone, wins, ret, grad, delta = data['round'][-1]
            require(int(rounds) == len(data['round']) <= 35 and
                    int(trials) == int(rounds)*16*n*(dialogs+solo), key)
            row = dict(run=key, model=model, n=n, dialogs=dialogs, solo=solo, seed=seed,
                       outcome=outcome, params=params, rounds=int(rounds), trials=int(trials),
                       time=int(time), alone=int(alone), wins=int(wins), reward=float(ret),
                       grad_sq=float(grad), delta_sq=float(delta), cpu_ns=int(cpu))
            require(len(data['agent']) == n and len(data['cost']) == 4, key)
            for values in data['agent']:
                agents.append(dict(run=key, **dict(zip(
                    'agent observations choices candidates tokens iterations proposals posteriors'.split(),
                    map(int, values), strict=True))))
            for index, ns, events, units in data['cost']:
                prefix = ['generate', 'listen', 'act', 'update'][int(index)]
                for suffix, value in zip(['ns', 'events', 'units'], [ns, events, units]):
                    row[prefix+'_'+suffix] = int(value)
            current = agents[-n:]
            require(all(v['observations'] == int(rounds)*16*(2*dialogs+solo)
                        for v in current), key)
            require(row['time'] == row['generate_units'] + row['act_units']
                    and row['generate_units'] == row['listen_units']
                    and sum(v['choices'] for v in current) ==
                    row['time'] + row['generate_events'] + row['act_events'], key)
            require(abs(row['delta_sq']*3600-row['grad_sq']) < 1e-9, key)
            for index, size, count, median, p95 in data['length']:
                lengths.append(dict(run=key, stage=index, length=size, count=count,
                                    median_ns=median, p95_ns=p95))
            require(len(data['eval']) == 4*n*(n-1), key)
            totals = defaultdict(Counter)
            for values in data['eval']:
                same, own, i, j, *counts = map(int, values)
                stats = dict(zip(FIELDS, counts, strict=True))
                totals[same, own].update(stats)
                if stats['n']:
                    directions.append(dict(run=key, matched=same, self=own,
                                           speaker=i, partner=j, **stats))
            budget = 35*16*n*(dialogs+solo)*14
            failed = False
            for own, prefix in enumerate(['other', 'self']):
                s = totals[0, own]
                require(s['n'] == totals[0, 0]['n'] == 3*totals[1, own]['n'], key)
                require(s['n'] <= 1920*n, key)
                failed |= s['n']-s['fast'] > 192*n or (
                    s['n'] == 1920*n and (not s['last'] or s['time'] > 4*s['last']))
                for field in FIELDS[:5]:
                    row[prefix+'_'+field] = s[field]
            if int(time) > budget:
                require(outcome == 'budget' and not s['n'], key)
            else:
                require(int(rounds) == 35 and (failed or s['n'] == 1920*n)
                        and outcome == ('evaluation' if failed else 'pass'), key)
            results.append(row)
            failures += outcome != 'pass'
            if failures == 4:
                break
    require(len(list(root.glob('*.txt'))) == len(results), 'unexpected runs')
    write('results.csv', results)
    write('directions.csv', directions)
    write('agents.csv', agents)
    write(root/'lengths.csv', lengths)
    return results


def pairs(rows):
    lookup = {(r['model'], r['n'], r['dialogs'], r['solo'], r['seed']): r for r in rows}
    groups = defaultdict(list)
    for (model, n, d, solo, seed), a in lookup.items():
        contrasts = []
        if solo:
            contrasts += [('add', model, n, 1, 0), ('replace', model, n, 2, 0)]
        if n == 3:
            contrasts.append(('population', model, 2, d, solo))
        if model in MODELS[:6:2]:
            contrasts.append(('reader', MODELS[MODELS.index(model)+1], n, d, solo))
        for factor, m, size, dialogs, alone in contrasts:
            b = lookup.get((m, size, dialogs, alone, seed))
            if not b:
                continue
            diff = dict(factor=factor, a=a['run'], b=b['run'],
                        budget_diff=int(a['outcome']=='budget')-int(b['outcome']=='budget'))
            if a['other_n'] and b['other_n']:
                for branch in ['other_', 'self_']:
                    for field in ['first', 'last', 'fast']:
                        k = branch+field
                        diff[k] = round(a[k]/a[branch+'n'] - b[k]/b[branch+'n'], 7)
            groups[factor].append(diff)
    for factor, group in groups.items():
        paired = [r['self_last'] for r in group if 'self_last' in r]
        print(factor, len(group), len(paired), mean(paired) if paired else None,
              stdev(paired) if len(paired) > 1 else None)
    write('paired.csv', sorted(sum(groups.values(), []), key=len, reverse=True))


if __name__ == '__main__':
    rows = collect(*map(Path, sys.argv[1:]))
    print(Counter(r['outcome'] for r in rows))
    pairs(rows)
