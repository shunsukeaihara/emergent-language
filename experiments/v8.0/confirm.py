"""Paired inference on a frozen confirmation plan. Never triggers training."""
from comparisons import outcomes, select
from pathlib import Path
from statistics import mean, stdev
import csv
from collections import Counter
from math import comb
from random import Random
from itertools import combinations


def sign_flip(values):
    # Integer multiples of a quarter in the four mandatory cells.
    dist=Counter({0:1})
    for v in values:
        new=Counter()
        for total,n in dist.items():
            new[total+v]+=n
            new[total-v]+=n
        dist=new
    return sum(n for k,n in dist.items() if abs(k)>=abs(sum(values)))/2**len(values)


def summarize(values):
    rng=Random(1800)
    samples=sorted(mean(rng.choices(values,k=len(values))) for _ in range(10000))
    return dict(n=len(values),delta=mean(values),sd=stdev(values),
                low=samples[249],high=samples[9749],low98=samples[82],high98=samples[9916],
                p=sign_flip(values))


def primary(data):
    rows=[[],[],[]]
    for seed in range(1811,1827):
        a,b,c,d=[data[seed,3,1,0,actor,clip] for actor in (0,1) for clip in (0,1)]
        rows[0].append((c+d-a-b)/2)
        rows[1].append((b+d-a-c)/2)
        rows[2].append(d-c-b+a)
    tests=[summarize(v) for v in rows]
    last=0
    for i,k in enumerate(sorted(range(3),key=lambda k:tests[k]['p'])):
        last=max(last,min(1,tests[k]['p']*(3-i)))
        tests[k].update(holm=last,supported=last<.05 and abs(tests[k]['delta'])>=.125)
    return tests


def binary(data,a,b):
    delta=[data[(s,*a)]-data[(s,*b)] for s in range(1811,1827)]
    better=delta.count(1)
    worse=delta.count(-1)
    n=better+worse
    exact=min(1,2*sum(comb(n,i) for i in range(min(better,worse)+1))/2**n)
    return dict(better=better,worse=worse,tied=16-n,exact=exact,**summarize(delta))


if __name__=='__main__':
    choice=select(outcomes(Path('raw')))
    if not choice:
        raise SystemExit('Selection deferred: incomplete exploration')
    root=Path('confirmation')
    plan=[(s,*p) for s in range(1811,1827) for p in choice]
    assert plan==[tuple(map(int,r.split())) for r in (root/'plan').read_text().splitlines()]
    data={}
    for key,r in zip(plan,csv.DictReader((root/'ledger.csv').open()),strict=True):
        assert key==tuple(int(r[k]) for k in ('seed','n','role','x','critic','clip'))
        if r['state'] not in ('budget','lost','maintained','stopped'):
            raise SystemExit('Incomplete confirmation')
        data[key]=int(r['state']=='maintained')
    for name,test in zip(('critic','clip','interaction'),primary(data)):
        print(name,test)
    for a,b in combinations(choice,2):
        if sum(x!=y for x,y in zip(a,b))==1:
            print(a,b,binary(data,a,b))
