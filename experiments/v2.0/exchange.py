"""Analyze frozen word exchanges from saved records, without training."""
import csv
from collections import Counter
from itertools import permutations, product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from dialogue_analysis import final_checkpoint
from factorial import CONTRASTS, METHODS, SETTINGS, verify_version
from summarize import require, write
from summarize_curves import LIMITS, EXPERIENCE_FLAGS, POINTS

ROOT = Path('raw/exchange')
TASKS = list(permutations(range(4), 2))
DRAWS = 256
METRICS = ['coverage', 'different_rate', 'swap', 'swap_different', 'listener',
           'listener_different', 'swap_end', 'swap_end_different', 'listener_end',
           'same_goal', 'other_goal', 'goal_gap', 'own_success', 'swap_success',
           'own_cut', 'swap_cut', 'same_goal_end', 'other_goal_end', 'goal_gap_end']


def overlap(p, q):
    return sum(min(a, b) for a, b in zip(p, q, strict=True))


def read_run(condition, model, seed):
    n, d, s = SETTINGS[condition]
    file = ROOT/f'{model}_1_{n}_{d}_{s}_{seed}.txt'
    require(not file.with_suffix('.txt.err').read_text().strip(), file)
    lines = file.read_text().splitlines()
    require(lines[0].split() == ['config', *file.stem.split('_'), *LIMITS,
                                  *EXPERIENCE_FLAGS, '--exchange-final', str(DRAWS),
                                  '--curve', '10000'], file)
    require(lines[-1].startswith('end curve '), file)
    # 2D predates the extra counters. Compare all shared checkpoint fields.
    base = condition == '2D'
    ref = Path('raw/limited' if base else 'raw/factorial')/file.name
    old = ref.read_text().splitlines()
    flags = [] if base else EXPERIENCE_FLAGS
    require(old[0].split() == ['config', *file.stem.split('_'), *LIMITS,
                               *flags, '--curve', *map(str, POINTS)], ref)
    checkpoint = final_checkpoint(lines)
    require([v for v in checkpoint if not (base and v[0] == 'experience')]
            == final_checkpoint(old), file)
    records = iter(lines[1:])
    inputs, labels, responses = {}, {}, {}
    for k, (x, g), i in product(range(160), TASKS, range(n)):
        tag, *fields = next(records).split()
        a, b, c, h, idx = map(int, fields)
        require(tag == 'input' and (a, b, c, h) == (k, x, g, i) and idx >= -1, file)
        inputs[k, x, g, i] = idx
    for line in records:
        if not line.startswith('response '):
            break
        _, idx, x, j, word, *fields = line.split()
        idx, x, j = int(idx), int(x), int(j)
        require(0 < len(word) <= 16 and set(word) <= {'a','b'} and
                labels.setdefault(idx, (x, word)) == (x, word) and
                (idx, j) not in responses and len(fields) == 10, file)
        first = tuple(map(float, fields[:5]))
        end = tuple(int(a)/DRAWS for a in fields[5:])
        require(min(first + end) >= 0 and abs(sum(first) - 1) < 1e-10 and sum(end) == 1, file)
        responses[idx, j] = first, end
    for j in range(n):
        tag, who, *weights = line.split()
        require(tag == 'weights' and int(who) == j and len(weights) == 284
                and all(map(isfinite, map(float, weights))), file)
        line = next(records)
    require(line.startswith('point 10000 '), file)
    used = {v for v in inputs.values() if v > 0}
    require(set(responses) == set(product(used, range(n))) and
            len(set(labels.values())) == len(used), file)
    require(all(v <= 0 or labels[v][0] == x for (_, x, _, _), v in inputs.items()), file)
    return inputs, labels, responses, int(lines[-1].split()[-1])/1e9


def evaluate(inputs, responses, n):
    # i is the fixed listener. Compare i's own message a to j's message b.
    # For the listener comparison hold b fixed and compare i to its author j.
    total = Counter()
    for i, j in permutations(range(n), 2):
        for x, g in TASKS:
            row = Counter()
            for k in range(160):
                a, b = inputs[k, x, g, i], inputs[k, x, g, j]
                row['pairs'] += 1
                if min(a, b) <= 0:
                    row['cut_input' if -1 in (a, b) else 'silent_input'] += 1
                    continue
                row['valid'] += 1
                own, own_end = responses[a, i]
                swap, swap_end = responses[b, i]
                speaker, speaker_end = responses[b, j]
                score = overlap(own, swap)
                agreement = overlap(swap, speaker)
                end_score = overlap(own_end, swap_end)
                row['swap'] += score
                row['listener'] += agreement
                row['swap_end'] += end_score
                row['listener_end'] += overlap(swap_end, speaker_end)
                row['own_success'] += own_end[g]
                row['swap_success'] += swap_end[g]
                row['own_cut'] += own_end[4]
                row['swap_cut'] += swap_end[4]
                if a != b:
                    row['different'] += 1
                    row['swap_different'] += score
                    row['listener_different'] += agreement
                    row['swap_end_different'] += end_score
                for goal in range(4):
                    if goal in (x, g):
                        continue
                    alt = inputs[k, x, goal, j]
                    if alt > 0:
                        row['controls'] += 1
                        row['same_goal'] += score
                        row['other_goal'] += overlap(own, responses[alt, i][0])
                        row['same_goal_end'] += end_score
                        row['other_goal_end'] += overlap(own_end, responses[alt, i][1])
            total.update(row)
    return total


def rates(row):
    out = {k: row[k] for k in ('pairs', 'valid', 'silent_input', 'cut_input', 'different', 'controls')}
    require(out['valid'] + out['silent_input'] + out['cut_input'] == out['pairs'], out)
    out['coverage'] = row['valid']/row['pairs']
    out['different_rate'] = row['different']/row['valid'] if row['valid'] else None
    for metric in METRICS[2:]:
        if metric.startswith('goal_gap'):
            suffix = metric[len('goal_gap'):]
            out[metric] = (out['same_goal'+suffix] - out['other_goal'+suffix]
                           if row['controls'] else None)
            continue
        denom = 'different' if metric.endswith('_different') else (
            'controls' if metric.startswith(('same_goal', 'other_goal')) else 'valid')
        out[metric] = row[metric]/row[denom] if row[denom] else None
    return out


def expected():
    with open('factorial_runs.csv') as src:
        keys = [(r['condition'], r['model'], int(r['seed'])) for r in csv.DictReader(src)
                if r['rounds'] == '10000' and r['paired'] == '1']
    require(len(set(keys)) == len(keys) == 138, 'factorial runs')
    return keys


def dominant(inputs, labels, responses, n):
    # Same majority criterion as the earlier vocabulary analysis, including
    # silent or truncated utterances in the denominator of 160.
    for x, g in TASKS:
        for i in range(n):
            counts = Counter(inputs[k, x, g, i] for k in range(160))
            idx, freq = counts.most_common(1)[0]
            if idx <= 0 or freq <= 80:
                continue
            for j in range(n):
                first, end = responses[idx, j]
                yield dict(initial=f'{x:02b}', goal=f'{g:02b}', speaker=i,
                           message=labels[idx][1], frequency=freq, listener=j,
                           **dict(zip(['L0','L1','R0','R1','stop'], first)),
                           **dict(zip(['end_00','end_01','end_10','end_11','cut'], end)))


def analyze(condition, model, seed, details=None):
    n = SETTINGS[condition][0]
    inputs, labels, responses, cpu = read_run(condition, model, seed)
    if details is not None:
        details.extend(dict(condition=condition, model=model, seed=seed, **r)
                       for r in dominant(inputs, labels, responses, n))
    counts = evaluate(inputs, responses, n)
    require(counts['pairs'] == 1920*n*(n-1), condition)
    return dict(condition=condition, model=model, seed=seed, words=len(labels),
                cpu_s=cpu, **rates(counts))


def contrasts(grid):
    for (m, seed), (name, weights) in product(sorted({k[1:] for k in grid}), CONTRASTS.items()):
        row = dict(contrast=name, model=m, seed=seed)
        for metric in METRICS:
            values = [(w, grid[c, m, seed][metric]) for c, w in weights.items()]
            row[metric] = (sum(w*v for w, v in values)
                           if all(v is not None for w, v in values) else None)
        yield row


def summarize(rows, key, levels):
    for level, model in product(levels, ['all', *METHODS]):
        group = [r for r in rows if r[key] == level and (model == 'all' or r['model'] == model)]
        result = {key: level, 'model': model, 'populations': len(group)}
        for metric in METRICS:
            x = [r[metric] for r in group if r[metric] is not None]
            result[metric] = mean(x) if x else None
            result[metric+'_sd'] = stdev(x) if len(x) > 1 else None
            result[metric+'_n'] = len(x)
        yield result


def main():
    verify_version(ROOT)
    keys = expected()
    require(len(list(ROOT.glob('*.txt'))) == len(keys), 'incomplete or unexpected files')
    details = []
    grid = {k: analyze(*k, details=details) for k in keys}
    write('exchange_messages.csv', details)
    pairs = list(contrasts(grid))
    write('exchange_runs.csv', list(grid.values()))
    write('exchange_summary.csv', list(summarize(grid.values(), 'condition', SETTINGS)))
    write('exchange_pairs.csv', pairs)
    write('exchange_effects.csv', list(summarize(pairs, 'contrast', CONTRASTS)))


if __name__ == '__main__':
    main()
