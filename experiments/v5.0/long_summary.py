"""Matched learning curves and predeclared stability checks, without training."""
import csv
from collections import Counter
from math import sqrt
from statistics import mean, stdev
from readings import ROOT, LONG_POINTS, collect, require, write


def classify(rates):
    last = [rates[t] for t in (30000,35000,40000)]
    width = max(last)-min(last)
    change = last[-1]-last[0]
    if width <= 2+1e-12:
        result = 'high' if min(last)>=90 else 'stable'
    elif change >= 5-1e-12:
        result = 'rising'
    elif change <= -5+1e-12:
        result = 'falling'
    else:
        result = 'unclear'
    return dict(start=rates[10000],end=last[-1],gain=last[-1]-rates[10000],
                width=width,late_change=change,result=result)


def check_prefix(name, rows):
    # The previous run's CSV files also work in a checkout without the old raw logs.
    with (ROOT/f'explore_{name}.csv').open() as f:
        prior = {(int(r['seed']),int(r['limit']),int(r['rounds']),r.get('matched'),r.get('own')):r
                 for r in csv.DictReader(f) if r['side']=='4'}
    for r in rows:
        if r['limit']==128 or r['rounds']>10000:
            continue
        key = (r['seed'],r['limit'],r['rounds'],*(str(r[k]) if k in r else None for k in ('matched','own')))
        for k,v in r.items():
            if k!='cpu_s':
                require(prior[key][k]==('' if v is None else str(v)),(key,k))


def contrast(name, values):
    n = len(values)
    if n:
        sd = stdev(values) if n>1 else None
        print(name,n,mean(values),sd,sd/sqrt(n) if sd else sd,
              [sum((x>0)-(x<0)==sign for x in values) for sign in (1,0,-1)])


def speech(seed,limit):
    stage = 'long'
    positions = Counter()
    for line in (ROOT/f'raw/{stage}/{seed}_4_{limit}.txt').read_text().splitlines():
        if line.startswith('word '):
            _,i,x,g,w,n = line.split()
            for axis,delta in [('column',int(g)%4-int(x)%4),('row',int(g)//4-int(x)//4)]:
                positions[int(i),axis,(delta>0)-(delta<0),w] += int(n)
    for (speaker,axis,sign,w),count in sorted(positions.items()):
        yield dict(seed=seed,limit=limit,speaker=speaker,axis=axis,sign=sign,word=w,count=count)


def main():
    tables = collect('long')
    for name in ('training','runs'):
        check_prefix(name,tables[name])
    rates = {}
    for r in tables['runs']:
        if not r['matched'] and not r['own']:
            rates.setdefault((r['seed'],r['limit']),{})[r['rounds']] = 100*r['last']/r['n']
    tables['stability'] = []
    for (seed,limit),curve in sorted(rates.items()):
        tables['stability'].append(dict(seed=seed,limit=limit,**classify(curve)))
    for limit in (64,128):
        rows = [r for r in tables['stability'] if r['limit']==limit]
        contrast(f'gain {limit}',[r['gain'] for r in rows])
        print(limit,'stable including high',sum(r['result'] in ('stable','high') for r in rows),
              'high',sum(r['result']=='high' for r in rows))
        for step in LONG_POINTS[8:]:
            vs = [v[step] for (_,t),v in rates.items() if t==limit]
            if vs:
                print(step,round(mean(vs),3),round(stdev(vs),3) if len(vs)>1 else None)
    tables['paired'] = []
    for lo,hi in [(64,128)]:
        pairs = [s for s in range(1200,1208) if (s,lo) in rates and (s,hi) in rates]
        for t in LONG_POINTS[8:]:
            ds = [rates[s,hi][t]-rates[s,lo][t] for s in pairs]
            tables['paired'].extend(dict(seed=s,low=lo,high=hi,rounds=t,delta=d) for s,d in zip(pairs,ds))
            if t in (10000,40000):
                contrast(f'{hi}-{lo} at {t}',ds)
    high = [(r['seed'],r['limit']) for r in tables['stability'] if r['result']=='high']
    tables['speech'] = [row for seed,limit in high for row in speech(seed,limit)]
    tables.pop('probes')
    for name in ('directions',):
        tables[name] = [{k:v for k,v in row.items() if not k.startswith(('length_','all_'))}
                        for row in tables[name]]
    for name,rows in tables.items():
        if rows:
            write(ROOT/f'long_{name}.csv',rows)


if __name__=='__main__':
    main()
