"""Summarize the six experience conditions from saved curves only."""
import csv
import hashlib
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from summarize import require, write
from summarize_curves import BRANCHES, METHODS, POINTS, SEEDS, parse

ROOT = Path('raw/factorial')
SETTINGS = {f'{n}{name}': (n, dialogues, solo)
            for n in (2, 3) for name, dialogues, solo in
            [('D', 1, 0), ('S', 1, 1), ('B', 2, 0)]}
METRICS = ['other_first', 'self_first', 'other_last', 'self_last',
           'other_fast', 'self_fast', 'other_cut', 'self_cut',
           'silent', 'other_failure_end', 'self_failure_end']
# Every coefficient vector refers to the same model, initialization and checkpoint.
CONTRASTS = {
    '3D-2D': {'3D': 1, '2D': -1},
    '3S-2S': {'3S': 1, '2S': -1},
    '3B-2B': {'3B': 1, '2B': -1},
    '2S-2D': {'2S': 1, '2D': -1},
    '3S-3D': {'3S': 1, '3D': -1},
    '2S-2B': {'2S': 1, '2B': -1},
    '3S-3B': {'3S': 1, '3B': -1},
    '(3S-3D)-(2S-2D)': {'3S': 1, '3D': -1, '2S': -1, '2D': 1},
    '(3S-3B)-(2S-2B)': {'3S': 1, '3B': -1, '2S': -1, '2B': 1},
}


def extract(v, name):
    n, d, s = SETTINGS[name]
    t = int(v['rounds'])
    denominator = 1920*n
    require(int(v['trials']) == 16*n*(d+s)*t, name)
    row = dict(condition=name, model=v['model'], seed=int(v['seed']), rounds=t,
               per_branch=denominator)
    for b in BRANCHES:
        require(int(v[b+'_n']) == denominator, row)
        for measure in ('first', 'last', 'fast'):
            key = b+'_'+measure
            row[key] = int(v[key])/denominator
        row[b+'_cut'] = (int(v[b+'_message_cuts']) + int(v[b+'_dialogue_cuts']))/denominator
    row['silent'] = int(v['other_silent'])/denominator
    # Partition final failures: initial silence, cutoff, or voluntary stop
    # after at least one response with the target unmet.
    for b in BRANCHES:
        failed_end = denominator - sum(int(v[b+'_'+suffix]) for suffix in
                                       ('last', 'silent', 'message_cuts', 'dialogue_cuts'))
        require(failed_end >= 0, v['model'])
        row[b+'_failure_end'] = failed_end/denominator
    row.update(efficient=int(v['efficient']), trials=int(v['trials']),
               train_time=int(v['train_time']), direct_time=int(v.get('direct_time', 0)),
               message_cuts=int(v['message_cuts']), dialogue_cuts=int(v['dialogue_cuts']),
               cpu_s=int(v['cpu_ns'])/1e9, observations_per_agent=16*t*(2*d+s))
    for i in range(3):
        row[f'choices_{i}'] = v.get(f'choices_{i}')
    return row


def verify_version(root, published=None):
    version = root/'version'
    if hashlib.sha256(version.read_bytes()).hexdigest() == published:
        return
    for line in version.read_text().splitlines():
        digest, file = line.split()
        require(hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file)


def collect():
    verify_version(ROOT, 'f25ffaa7213762b6e94a5b19b4ed9af8a2d74e705ee87230b7c956ca3bce8164')
    reference = Path('limited.csv')
    require(hashlib.sha256(reference.read_bytes()).hexdigest() ==
            '9ec867f7c0748c03f2babc8eba525b7468099278bc0d1f38cbcaebbe12886e94', reference)
    data = {}
    with reference.open() as f:
        for r in csv.DictReader(f):
            require(not r['interrupted'], r['model'])
            row = extract(r, '2D')
            data[row['model'], row['seed'], row['rounds'], '2D'] = row
    expected = set()
    missing = set()
    for (name, condition), m, seed in product(SETTINGS.items(), METHODS, SEEDS):
        if name == '2D':
            continue
        n, d, s = condition
        file = ROOT/f'{m}_1_{n}_{d}_{s}_{seed}.txt'
        expected.add(file)
        error = file.with_suffix('.txt.err').read_text().strip()
        require(error in ('', 'std::bad_alloc'), file)
        rows = list(parse(file, m, seed, interrupted=bool(error), limited=True, condition=condition))
        for v in rows:
            data[m, seed, v['rounds'], name] = extract(v, name)
        missing.update((m, seed, t, name) for t in POINTS[len(rows):])
    require(expected == set(ROOT.glob('*.txt')), 'unexpected or missing run')
    require(set(data) | missing == set(product(METHODS, SEEDS, POINTS, SETTINGS)), 'incomplete grid')
    for (m, seed, t, name), row in data.items():
        row['interrupted'] = 'std::bad_alloc' if (m, seed, POINTS[-1], name) in missing else ''
        row['paired'] = int(all((m, seed, POINTS[-1], c) in data for c in SETTINGS))
    return data


def compare(data):
    for m, seed, t, (label, weights) in product(METHODS, SEEDS, POINTS, CONTRASTS.items()):
        if not all((m, seed, t, c) in data for c in SETTINGS):
            continue
        row = dict(contrast=label, model=m, seed=seed, rounds=t)
        for k in METRICS:
            row[k] = sum(w*data[m, seed, t, name][k] for name, w in weights.items())
        row['improved'] = (int(row['self_last'] >= .05-1e-12 and row['other_last'] >= -.05-1e-12)
                           if len(weights) == 2 else None)
        yield row


def summarize(rows, key, levels):
    output = []
    for level, model, t in product(levels, [*METHODS, 'all'], POINTS):
        group = [r for r in rows if r[key] == level and r['rounds'] == t
                 and (model == 'all' or r['model'] == model)]
        row = {key: level, 'model': model, 'rounds': t, 'populations': len(group)}
        if key == 'condition':
            row['per_branch'] = sum(r['per_branch'] for r in group)
            row['efficient'] = sum(r['efficient'] for r in group)
        else:
            row['improved'] = (sum(r['improved'] for r in group)
                               if group[0]['improved'] is not None else None)
        for k in METRICS:
            x = [r[k] for r in group]
            row[k] = mean(x)
            row[k+'_sd'] = stdev(x)
        output.append(row)
    return output


if __name__ == '__main__':
    grid = collect()
    complete = {k: v for k, v in grid.items() if v['paired']}
    finished = [r for r in grid.values() if not r['interrupted']]
    write('factorial_finished.csv', summarize(finished, 'condition', SETTINGS))
    pairs = list(compare(complete))
    write('factorial_runs.csv', list(grid.values()))
    write('factorial_accuracy.csv', summarize(complete.values(), 'condition', SETTINGS))
    write('factorial_effects.csv', summarize(pairs, 'contrast', CONTRASTS))
    write('factorial_pairs.csv', [r for r in pairs if r['rounds'] == POINTS[-1]])
