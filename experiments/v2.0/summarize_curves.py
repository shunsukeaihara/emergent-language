"""Validate complete frozen evaluations and summarize paired learning curves."""
import csv
import hashlib
import math
import argparse
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from summarize import FIELDS, MODELS, require, write

ROOT = Path('raw/curves')
POINTS = (35, 100, 300, 1000, 3000, 10000)
SEEDS = range(100, 104)
METHODS = MODELS[:6]
BRANCHES = ('other', 'self')


LIMITS = ['--max-message', '16', '--max-time', '64']
CUT_FIELDS = ['message_cuts', 'dialogue_cuts']


EXPERIENCE_FLAGS = ['--counts', '--independent-partners']


def parse(path, model, seed, interrupted=False, limited=False, condition=None):
    lines = iter(path.read_text().splitlines())
    population, dialogs, solo = condition or (2, 1, 0)
    per_round = 16*population*(dialogs+solo)
    config = ['config', *model.split('_'), '1', str(population), str(dialogs), str(solo),
              str(seed), *(LIMITS if limited else []), *(EXPERIENCE_FLAGS if condition else []),
              '--curve', *map(str, POINTS)]
    fields = FIELDS + CUT_FIELDS if limited else FIELDS
    last_cuts = (0, 0)
    require(next(lines).split() == config, path)
    previous = total = 0
    for point in POINTS:
        line = next(lines, None)
        if line is None and interrupted:
            return
        require(line is not None, path)
        (label, t, trials, time, wins, ret, grad, update, reward, messages,
         symbols, writes, g, u, d, cpu) = line.split()
        steps = point - previous
        require(label == 'point' and int(t) == point and int(trials) == per_round*point, path)
        require(int(time) == total + int(symbols) + int(writes), path)
        require(math.isclose(float(g), 3600*float(u), rel_tol=1e-9), path)
        previous, total = point, int(time)
        row = dict(model=model, seed=seed, rounds=point, trials=int(trials),
                   train_time=total, train_wins=int(wins), train_return=float(ret),
                   grad_sq=float(grad), update_sq=float(update), cpu_ns=int(cpu),
                   reward=float(reward)/(per_round*steps), messages=int(messages),
                   symbols=int(symbols), writes=int(writes),
                   length=int(symbols)/int(messages) if int(messages) else None,
                   writes_per_trial=int(writes)/(per_round*steps),
                   grad_rms=math.sqrt(float(g)/(population*steps)),
                   update_rms=math.sqrt(float(u)/(population*steps)),
                   displacement=math.sqrt(float(d)/population))
        if limited:
            tag, *counts = next(lines).split()
            cuts = tuple(map(int, counts))
            require(tag == 'cuts' and len(cuts) == 2 and
                    all(a >= b for a, b in zip(cuts, last_cuts)) and
                    sum(cuts) + int(wins) <= int(trials) and
                    (solo or total <= 64*int(trials)), path)
            row.update(zip(CUT_FIELDS, cuts))
            # Dialogue cuts may occur mid-utterance or during the response.
            # The log does not distinguish them. Bound the mean instead of
            # assigning the partial prefix to a completed utterance.
            attempts = int(messages) + cuts[0] - last_cuts[0]
            possible = attempts + cuts[1] - last_cuts[1]
            row['length_min'] = int(symbols)/possible if possible else None
            row['length_max'] = int(symbols)/attempts if attempts else None
            row['length'] = row['length_min'] if attempts == possible else None
            last_cuts = cuts
        for matched, branch in product(range(2), BRANCHES):
            prefix = ('matched_' if matched else '') + branch + '_'
            for i, j in product(range(population), repeat=2):
                if i == j:
                    continue
                label, same, own, speaker, partner, *values = next(lines).split()
                require(label == 'eval' and list(map(int, [same, own, speaker, partner]))
                        == [matched, BRANCHES.index(branch), i, j], path)
                require(int(values[0]) == (640 if matched else 1920)//(population-1), path)
                counts = dict(zip(fields, map(int, values), strict=True))
                require(min(counts.values()) >= 0, path)
                if limited:
                    n = counts['n']
                    failed = sum(counts[k] for k in CUT_FIELDS)
                    require(counts['fast'] <= counts['last'] <= n-failed and
                            counts['dialogue_cuts']*64 <= counts['time'] <= n*64, path)
                for k, value in counts.items():
                    row[prefix+k] = row.get(prefix+k, 0) + value
            for name, field in [('rate', 'last'), ('fast_rate', 'fast'),
                                ('first_rate', 'first'), ('mean_time', 'time')]:
                row[prefix+name] = row[prefix+field]/row[prefix+'n']
        require(row['other_silent'] == row['self_silent'], path)
        if condition:
            tag, direct, *agents = next(lines).split()
            require(tag == 'experience' and len(agents) == 2*population, path)
            row['direct_time'] = int(direct)
            require(0 <= row['direct_time'] <= total and
                    (solo or row['direct_time'] == 0) and
                    total-row['direct_time'] <= 64*point*16*population*dialogs, path)
            for i in range(population):
                observations, choices = map(int, agents[2*i:2*i+2])
                require(observations == 16*point*(2*dialogs+solo) and choices >= 0, path)
                row[f'obs_{i}'] = observations
                row[f'choices_{i}'] = choices
        row['efficient'] = int(all(10*row[b+'_fast'] >= 9*row[b+'_n'] and
                                   row[b+'_time'] <= 4*row[b+'_last'] for b in BRANCHES))
        yield row
    require(not interrupted and next(lines).split()[:2] == ['end', 'curve'] and not list(lines), path)


def collect(limited=False):
    root = Path("raw/limited") if limited else ROOT
    # The published runs predate the fallback for underflow in a MAP trial.
    version = root/'version'
    published = 'fc616b43838ff452c53e071df031779f37b49b1710577ca25e33174e792dc654'
    if limited:
        published = 'd3c5fdd38d40c269a06391dc5f36b562e16f7774d408ab739cea97825a283a41'
    if hashlib.sha256(version.read_bytes()).hexdigest() != published:
        for line in version.read_text().splitlines():
            digest, file = line.split()
            require(hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file)
    with open('results.csv') as source:
        original = {v['run']: v for v in csv.DictReader(source)}
    data = {}
    require(len(list(root.glob('*.txt'))) == len(SEEDS)*len(METHODS), root)
    for m, seed in product(METHODS, SEEDS):
        key = f'{m}_1_2_1_0_{seed}'
        error = (root/(key+'.txt.err')).read_text().strip()
        if error:
            print('Interrupted:', key, error)
        for r in parse(root/(key+'.txt'), m, seed, bool(error), limited):
            r['interrupted'] = error
            data[m, seed, r['rounds']] = r
            old = original[key]
            if not limited and r['rounds'] == int(old['rounds']):
                for a, b in [('train_time', 'time'), ('train_wins', 'wins'),
                             ('train_return', 'reward'), ('grad_sq', 'grad_sq'),
                             ('update_sq', 'delta_sq')]:
                    require(r[a] == float(old[b]), key)
    for (m, seed, t), r in data.items():
        for branch in BRANCHES:
            k = branch+'_rate'
            r[branch+'_change'] = r[k] - data[m, seed, 35][k]
            control = METHODS[METHODS.index(m) | 1]
            comparison = data.get((control, seed, t))
            r[branch+'_vs_control'] = (r[k]-comparison[k]
                                       if comparison and control != m
                                       and not comparison['interrupted'] and not r['interrupted']
                                       else None)
        r['progress'] = int(all(r[b+'_last'] - data[m, seed, 35][b+'_last'] >= 384
                                for b in BRANCHES))
    return data


def summarize(data, limited=False):
    summary = []
    for m, t in product(METHODS, POINTS):
        group = [data[m, s, t] for s in SEEDS if (m, s, t) in data
                 and not data[m, s, t]['interrupted']]
        row = dict(model=m, rounds=t, populations=len(group),
                   paired=sum(v['self_vs_control'] is not None for v in group),
                   progress=sum(v['progress'] for v in group),
                   efficient=sum(v['efficient'] for v in group))
        for field in ['reward', 'length', 'writes_per_trial', 'grad_rms', 'update_rms',
                      'displacement', 'other_rate', 'self_rate', 'other_change',
                      'self_change', 'other_vs_control', 'self_vs_control',
                      'other_first_rate', 'self_first_rate', 'other_fast_rate', 'self_fast_rate',
                      'other_mean_time', 'self_mean_time']:
            if limited and field == 'length':
                continue
            values = [v[field] for v in group if v[field] is not None]
            for fn in (mean, stdev):
                row[field+'_'+fn.__name__] = fn(values) if len(values) >= (1 if fn == mean else 2) else None
        if limited:
            for k in CUT_FIELDS + [b+'_'+k for b in BRANCHES for k in CUT_FIELDS]:
                row[k] = sum(v[k] for v in group)
        summary.append(row)
    write('limited_summary.csv' if limited else 'curve_summary.csv', summary)
    write('limited.csv' if limited else 'curves.csv', list(data.values()))


def compare_limits(data):
    # Pair only complete trajectories from the published unlimited experiment.
    baseline = Path('curves.csv')
    require(hashlib.sha256(baseline.read_bytes()).hexdigest() ==
            '90effaaa156285a7eeb14d030bde8509860c006bc8f5fe6e653af338a30413fb', baseline)
    with baseline.open() as source:
        old = {(r['model'], int(r['seed']), int(r['rounds'])): r
               for r in csv.DictReader(source) if not r['interrupted']}
    pairs = []
    for key, r in data.items():
        if r['interrupted'] or key not in old:
            continue
        before = old[key]
        row = dict(zip(('model', 'seed', 'rounds'), key))
        improved = True
        for branch in BRANCHES:
            for metric in ('last', 'fast', 'first', 'time'):
                field = branch+'_'+metric
                delta = r[field]-int(before[field])
                row[field] = delta / r[branch+'_n']
                if metric == 'last':
                    improved &= delta >= -192
                if metric == 'fast':
                    improved &= delta >= 192
        row['improved'] = int(improved)
        pairs.append(row)
    write('limited_pairs.csv', pairs)
    final = [r for r in pairs if r['rounds'] == POINTS[-1]]
    print('Improved:', sum(r['improved'] for r in final), 'of', len(final))
    for branch, field in product(BRANCHES, ('last', 'fast', 'time')):
        k = branch+'_'+field
        values = [r[k] for r in final]
        print(k, mean(values), stdev(values))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--limited', action='store_true')
    limited = parser.parse_args().limited
    data = collect(limited)
    if limited:
        compare_limits(data)
    summarize(data, limited)
