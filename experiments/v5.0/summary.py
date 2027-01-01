"""Aggregate saved runs only. Differences in percentage points."""
import argparse
import math
from statistics import mean, stdev

from readings import ROOT, STAGES, collect, write


def decide(stage, rows):
    if stage == 'pilot':
        return len(rows)==4
    by_key = {(r['seed'],r['side'],r['limit']):r for r in rows}
    deltas = []
    qualified = 0
    for seed in STAGES[stage][0]:
        wide = by_key.get((seed,4,10))
        small = by_key.get((seed,2,10))
        if wide:
            qualified += wide['success']>=90 and wide['length_min']>=5 and wide['A']>=.05
            if small:
                deltas.append(wide['length_min']-small['length_min'])
    threshold = 6 if stage=='explore' else 12
    above = sum(d>=5-1e-12 for d in deltas)
    print('pairs',len(deltas),'delta >= 5',above,'joint',qualified)
    return above>=threshold and qualified>=threshold and mean(deltas)>=5-1e-12


def comparisons(rows):
    by_key = {(r['seed'],r['side'],r['limit']):r for r in rows}
    for name,a,b in [('S10',(4,10),(2,10)),('S64',(4,64),(2,64)),
                     ('T2',(2,64),(2,10)),('T4',(4,64),(4,10))]:
        values = []
        for seed in sorted({r['seed'] for r in rows}):
            x,y = (by_key.get((seed,*k)) for k in (a,b))
            if x and y:
                d = x['length_min']-y['length_min']
                values.append(d)
                yield dict(comparison=name,seed=seed,delta=d)
        if values:
            sd = stdev(values) if len(values)>1 else math.nan
            print(name,mean(values),sd,sd/math.sqrt(len(values)),
                  [sum((v>0)-(v<0)==sign for v in values) for sign in (1,0,-1)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=STAGES)
    parser.add_argument('--require-pass',action='store_true')
    args = parser.parse_args()
    tables = collect(args.stage)
    tables['differences'] = list(comparisons(tables['probes']))
    for name,rows in tables.items():
        if rows:
            write(ROOT/f'{args.stage}_{name}.csv',rows)
    passed = decide(args.stage,tables['probes'])
    print('pass',passed)
    if args.require_pass and not passed:
        raise SystemExit(1)
