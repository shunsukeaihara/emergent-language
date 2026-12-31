"""Validate complete frozen evaluations and summarize paired learning curves."""
import csv
import hashlib
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from summarize import FIELDS, MODELS, require, write

ROOT = Path('raw/curves')
POINTS = (35, 100, 300, 1000, 3000, 10000)
SEEDS = range(100, 104)
METHODS = MODELS[:6]
BRANCHES = ('other', 'self')


def parse(path, model, seed, interrupted=False):
    lines = iter(path.read_text().splitlines())
    config = ['config', *model.split('_'), '1', '2', '1', '0', str(seed),
              '--curve', *map(str, POINTS)]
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
        require(label == 'point' and int(t) == point and int(trials) == 32*point, path)
        require(int(time) == total + int(symbols) + int(writes), path)
        require(math.isclose(float(g), 3600*float(u), rel_tol=1e-9), path)
        previous, total = point, int(time)
        row = dict(model=model, seed=seed, rounds=point, trials=int(trials),
                   train_time=total, train_wins=int(wins), train_return=float(ret),
                   grad_sq=float(grad), update_sq=float(update), cpu_ns=int(cpu),
                   reward=float(reward)/(32*steps), messages=int(messages),
                   symbols=int(symbols), writes=int(writes),
                   length=int(symbols)/int(messages) if int(messages) else None,
                   writes_per_trial=int(writes)/(32*steps),
                   grad_rms=math.sqrt(float(g)/(2*steps)),
                   update_rms=math.sqrt(float(u)/(2*steps)),
                   displacement=math.sqrt(float(d)/2))
        for matched, branch in product(range(2), BRANCHES):
            prefix = ('matched_' if matched else '') + branch + '_'
            for i in range(2):
                label, same, own, speaker, partner, *values = next(lines).split()
                require(label == 'eval' and list(map(int, [same, own, speaker, partner]))
                        == [matched, BRANCHES.index(branch), i, 1-i], path)
                require(int(values[0]) == (640 if matched else 1920), path)
                for k, value in zip(FIELDS, values, strict=True):
                    row[prefix+k] = row.get(prefix+k, 0) + int(value)
            for name, field in [('rate', 'last'), ('fast_rate', 'fast'),
                                ('first_rate', 'first'), ('mean_time', 'time')]:
                row[prefix+name] = row[prefix+field]/row[prefix+'n']
        require(row['other_silent'] == row['self_silent'], path)
        row['efficient'] = int(all(row[b+'_fast'] >= 3456 and
                                   row[b+'_time'] <= 4*row[b+'_last'] for b in BRANCHES))
        yield row
    require(not interrupted and next(lines).split()[:2] == ['end', 'curve'] and not list(lines), path)


def collect():
    # The published runs predate the fallback for underflow in a MAP trial.
    version = ROOT/'version'
    published = 'fc616b43838ff452c53e071df031779f37b49b1710577ca25e33174e792dc654'
    if hashlib.sha256(version.read_bytes()).hexdigest() != published:
        for line in version.read_text().splitlines():
            digest, file = line.split()
            require(hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file)
    with open('results.csv') as source:
        original = {v['run']: v for v in csv.DictReader(source)}
    data = {}
    require(len(list(ROOT.glob('*.txt'))) == len(SEEDS)*len(METHODS), ROOT)
    for m, seed in product(METHODS, SEEDS):
        key = f'{m}_1_2_1_0_{seed}'
        error = (ROOT/(key+'.txt.err')).read_text().strip()
        if error:
            print('Interrupted:', key, error)
        for r in parse(ROOT/(key+'.txt'), m, seed, bool(error)):
            r['interrupted'] = error
            data[m, seed, r['rounds']] = r
            old = original[key]
            if r['rounds'] == int(old['rounds']):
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


def summarize(data):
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
            values = [v[field] for v in group if v[field] is not None]
            for fn in (mean, stdev):
                row[field+'_'+fn.__name__] = fn(values) if len(values) >= (1 if fn == mean else 2) else None
        summary.append(row)
    write('curve_summary.csv', summary)
    write('curves.csv', list(data.values()))


if __name__ == '__main__':
    summarize(collect())
