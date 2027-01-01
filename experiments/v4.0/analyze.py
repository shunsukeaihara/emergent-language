"""Aggregate saved records by independently trained population. No simulation."""
import argparse
import hashlib
import math
from collections import defaultdict
from itertools import product
from statistics import mean, stdev

from records import BITS, POINTS, ROOT, STAGES, read_run, require, write


def collect(stage):
    root = ROOT/'raw'/stage
    # Check the recorded simulator sources, without requiring a built binary.
    version = (root/'version').read_text()
    files = {name: digest for digest, name in map(str.split, version.splitlines())}
    require('../v2.0/experiment.cpp' in files and 'run.sh' in files, root)
    for name, digest in files.items():
        if name != '../v2.0/build/experiment':
            require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name)
    if stage != 'pilot':
        require(version == (ROOT/'raw/pilot/version').read_text(), 'different pilot build')
    revision = (root/'environment').read_text().splitlines()[0]
    limits = (2,) if stage == 'verify' else (2, 16)
    plan = list(product(STAGES[stage], BITS, limits))
    names = {f'{s}_{r}_{l}' for s, r, l in plan}
    require(all(p.stem in names for p in root.glob('*.*')), root)
    completion, training, evaluation, primary = [], [], [], []
    for seed, repeat, limit in plan:
        path = root/f'{seed}_{repeat}_{limit}.txt'
        status, error = path.with_suffix('.status'), path.with_suffix('.err')
        reason = 'missing or interrupted'
        cpu = None
        if status.exists() and path.exists() and error.exists():
            code = int(status.read_text())
            err = error.read_text().strip()
            if code or err:
                reason = f'exit {code} {err}'.strip()
            else:
                train, runs, hist, cpu = read_run(path, seed, repeat, limit)
                reason = 'complete'
                training.extend(train)
                evaluation.extend(runs)
                if not repeat and limit == 2:
                    for ((i, j, x, g), word), states in hist.items():
                        if i != j and x != g:
                            primary.append(dict(seed=seed, speaker=i, listener=j, x=x, g=g,
                                                word=word, incomplete=states[0],
                                                **{f'y{k}': v for k, v in enumerate(states[1:])}))
        completion.append(dict(seed=seed, repeat=repeat, limit=limit, revision=revision,
                               status=reason, cpu_s=cpu))
    return completion, training, evaluation, primary


def ratio(a, b):
    return a/b if b else None


def measures(v):
    n = v['n']
    result = {k: v[k]/n for k in ('first', 'last', 'fast', 'time', 'writes', 'silent',
              'message_cuts', 'dialogue_cuts', 'first_message_cuts', 'first_action_cuts')}
    result.update(words=v['words'], per_success=ratio(v['time'], v['last']),
                  first_length=ratio(v['first_symbols'], v['eligible']),
                  writes_per_response=ratio(v['writes'], v['utterances']))
    for mode in ('all', 'same'):
        if v[mode+'_first'] is not None:
            result[mode+'_first'] = v[mode+'_first']/n
            result[mode+'_change'] = ratio(v[mode+'_changed'], v['eligible'])
    return result


def summarize(rows):
    groups = defaultdict(list)
    for v in rows:
        key = tuple(v[k] for k in ('repeat', 'limit', 'rounds', 'matched', 'own'))
        groups[key].append(measures(v))
    for (repeat, limit, point, matched, own), group in sorted(groups.items()):
        r = dict(repeat=repeat, limit=limit, rounds=point, matched=matched,
                 own=own, populations=len(group), per_population=1280 if matched else 3840)
        for name in group[0]:
            values = [v[name] for v in group if v[name] is not None]
            if len(values) < len(group):
                r[name+'_available'] = len(values)
            r[name] = mean(values) if values else None
            r[name+'_sd'] = stdev(values) if len(values) > 1 else None
        yield r


def contrasts(rows):
    # Record integer differences before computing signs or thresholds.
    groups = defaultdict(list)
    grid = {(v['seed'],v['repeat'],v['limit'],v['rounds'],v['own']): v
            for v in rows if not v['matched']}
    for (seed, repeat, limit, point, own), v in grid.items():
        def compare(name, control):
            if control is not None:
                groups[repeat,limit,point,own,name].append(
                    (seed, v['first']-control, v['n']))
        if not repeat:
            ref = grid.get((seed,1,limit,point,own))
            compare('no_minus_repeat', ref and ref['first'])
        if limit == 2:
            ref = grid.get((seed,repeat,16,point,own))
            compare('short_minus_long', ref and ref['first'])
        for mode in ('all', 'same'):
            if v[mode+'_changed']:
                compare('normal_minus_'+mode, v[mode+'_first'])
    for (repeat, limit, point, own, name), pairs in sorted(groups.items()):
        diff = [d/n for _, d, n in pairs]
        sd = stdev(diff) if len(diff) > 1 else None
        yield dict(repeat=repeat, limit=limit, rounds=point, own=own, contrast=name,
                   pairs=len(diff), mean=mean(diff), sd=sd,
                   se=sd/math.sqrt(len(diff)) if sd is not None else None,
                   positive=sum(x>0 for x in diff), zero=diff.count(0),
                   negative=sum(x<0 for x in diff),
                   **{str(seed): d/n for seed, d, n in pairs})


def decisions(rows, seeds):
    grid = {(v['seed'],v['repeat']): v for v in rows
            if v['limit'] == 2 and v['rounds'] == POINTS[-1] and not v['matched'] and not v['own']}
    for seed in seeds:
        a, b = grid.get((seed,0)), grid.get((seed,1))
        r = dict(seed=seed, task=None, above=None, drop=None, symbols=None, both=False,
                 improved=None, first=None, all_first=None, same_first=None,
                 drop_rate=None, repeat_first=None, improvement=None)
        if a:
            f, n = a['first'], a['n']
            r.update(first=f/n, all_first=a['all_first']/n, same_first=a['same_first']/n,
                     task=10*f >= 9*n, above=60*f >= 43*n)
            if a['same_changed']:
                d = f-a['same_first']
                r.update(drop=20*d >= n, drop_rate=d/n)
                r['symbols'] = r['above'] and r['drop']
                r['both'] = r['task'] and r['symbols']
            if b:
                d = f-b['first']
                r.update(repeat_first=b['first']/n, improved=20*d >= n, improvement=d/n)
        yield r


def wilson(k, n):
    z = 1.959963984540054
    mid = (k+z*z/2)/(n+z*z)
    half = z*math.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return mid-half, mid+half


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--require-pass', action='store_true')
    args = parser.parse_args()
    stage = args.stage
    completion, training, evaluation, primary = collect(stage)
    complete = [r for r in completion if r['status'] == 'complete']
    print(stage, len(complete), '/', len(completion), 'CPU s', sum(v['cpu_s'] for v in complete))
    if stage == 'pilot':
        require(len(complete) == 4 and not args.require_pass, 'incomplete pilot')
        return
    seeds = STAGES[stage]
    checks = list(decisions(evaluation, seeds))
    for key in ('task','above','drop','symbols','both','improved'):
        print(key, sum(v[key] is True for v in checks), '/', len(checks))
    passed = sum(r['both'] for r in checks)
    if args.require_pass:
        if stage != 'explore' or passed < 6:
            raise SystemExit('Independent verification requires at least 6/8 joint passes')
        return
    if stage == 'verify':
        print('replicated', passed >= 27, 'Wilson 95%', wilson(passed, len(seeds)))
    summaries = list(summarize(evaluation))
    paired = list(contrasts(evaluation))
    for name, table in [('completion',completion), ('training',training), ('runs',evaluation),
                        ('primary',primary), ('summary',summaries), ('contrasts',paired),
                        ('decisions',checks)]:
        if table:
            # Optional columns can be absent at early points or for missing pairs.
            fields = dict.fromkeys(k for v in table for k in v)
            write(ROOT/f'{stage}_{name}.csv', [fields | v for v in table])


if __name__ == '__main__':
    main()
