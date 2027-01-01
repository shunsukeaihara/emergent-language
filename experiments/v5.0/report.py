"""Print tables from summary CSV files. Each population has equal weight."""
import csv
import sys
from statistics import mean, stdev
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT/f'{sys.argv[1]}_{name}.csv').open() as f:
        return [{k:float(v) if v else None for k,v in row.items() if k not in ('status','revision')}
                for row in csv.DictReader(f)]


def show(*values):
    print('|',' | '.join(map(str,values)),'|')


def group(table,s,t,**filters):
    return [r for r in table if r['side']==s and r['limit']==t and
            all(r[k]==v for k,v in filters.items())]


def avg(rows,k):
    return mean(r[k] for r in rows)


def rate(rows,k):
    return mean(100*r[k]/r['n'] for r in rows)


def spread(rows,k,digits=2):
    vs = [r[k] for r in rows]
    return f'{mean(vs):.{digits}f} ± {stdev(vs):.{digits}f}'


def report():
    runs,training,probes,directions = map(read,['runs','training','probes','directions'])
    cpu = [r['cpu_s'] for r in read('completion') if r['cpu_s']]
    print('CPU',len(cpu),min(cpu),max(cpu),sum(cpu))
    conditions = sorted({(r['side'],r['limit']) for r in probes},key=lambda v:v[::-1])
    for s,t in conditions:
        p = group(probes,s,t)
        r = group(runs,s,t,rounds=10000,matched=0,own=0)
        d = group(directions,s,t)
        cost = [x['time']/x['last'] for x in r if x['last']]
        show(s,t,spread(p,'success'),sum(x['success']>=90 for x in p),
             *[f'{rate(r,k):.2f}' for k in ('first','silent','dialogue_cuts','message_cuts')],
             f'{mean(cost):.2f}' if len(cost)==len(r) else '—',
             *[f"{rate(group(runs,s,t,rounds=10000,matched=m,own=o),'last'):.2f}"
               for m,o in [(0,1),(1,0),(1,1)]])
        show(s,t,*[spread(p,k,5 if k=='A' else 3)
                   for k in ('length_min','length_mean','all_min','all_mean','A')],
             sum(x['length_changed']==0 for x in d),
             f"{100*avg(p,'length_changed')/avg(p,'length_target'):.2f}")
        print('extrema',max(x['A'] for x in p),max(x['length_min'] for x in p),
              'success range',min(x['success'] for x in p),max(x['success'] for x in p))
    for step in (0,35,100,300,1000,3000,5000,7000,10000):
        show(step,*[f"{rate(group(runs,s,t,rounds=step,matched=0,own=0),'last'):.2f}"
                    for s,t in conditions])
    for s,t in conditions:
        for step in (35,10000):
            r = group(training,s,t,rounds=step)
            show(s,t,step,f"{100*avg(r,'wins')/avg(r,'trials'):.2f}",
                 *[f"{avg(r,k)/avg(r,'interval_trials'):.3f}" for k in ('messages','writes')],
                 *[f'{avg(r,k):.5f}' for k in ('reward','grad_rms','update_rms')])
    for seed in sorted({int(r['seed']) for r in probes}):
        row = []
        for s,t in conditions:
            p = group(probes,s,t,seed=seed)
            row.append(' / '.join(f'{p[0][k]:.3f}' for k in ('success','length_min')) if p else '—')
        show(seed,*row)


if __name__=='__main__':
    report()
