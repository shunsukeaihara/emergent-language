"""Aggregate only completed, matched sets of frozen evaluations."""
from collections import Counter
from itertools import product
from math import sqrt
from statistics import mean, stdev

from records import (BRANCHES, CONTRASTS, METHODS, MODES, SETTINGS, cohort,
                     read, require, write)


def measures(v):
    n = v['n']
    return dict(first=v['first']/n, last=v['last']/n, fast=v['fast']/n,
                mean_time=v['time']/n, mean_utterances=v['utterances']/n,
                silent=v['silent']/n, cut=(v['message_cut']+v['dialogue_cut'])/n,
                recovery=v['recovered']/n)


def describe(values):
    n = len(values)
    sd = stdev(values) if n > 1 else None
    return dict(mean=mean(values), sd=sd, se=sd/sqrt(n) if sd is not None else None,
                positive=sum(x > 0 for x in values), zero=values.count(0),
                negative=sum(x < 0 for x in values))


def collect():
    data, rows, status = {}, [], []
    runs = cohort()
    for key, ref in runs.items():
        c, model, seed = key
        cache = {}
        cost = 0
        for mode in MODES:
            try:
                counts, cpu = read(key,mode,ref)
            except FileNotFoundError:
                if mode == 'normal':
                    raise
                continue
            cache[mode] = counts
            cost += cpu
        require(cost <= 900e9, key)
        status.append(dict(condition=c,model=model,seed=seed,cpu_s=cost/1e9,
                           **{m:int(m in cache) for m in MODES}))
        if len(cache) != len(MODES):
            continue
        for (a,b), base in cache['normal'].items():
            for mode, counts in cache.items():
                v = counts[a,b]
                if mode == 'later':
                    require(v['first'] == base['first'], key)
                data[c,model,seed,a,b,mode] = v
                rows.append(dict(condition=c,model=model,seed=seed,matched=a,
                                 branch=b,mode=mode,**v,
                                 **{'drop_'+k:(base[k]-v[k])/v['n']
                                    for k in ['first','last','fast']}))
    write('completion.csv',status)
    complete = {(m,s) for c,m,s in runs if (c,m,s,0,'other','normal') in data
                and all((d,m,s,0,'other','normal') in data for d in SETTINGS)}
    print('Completed',Counter(r['condition'] for r in status if all(r[m] for m in MODES)),
          'common',len(complete))
    require(complete,'no common sets')
    write('runs.csv',rows)
    return data, sorted(complete)


def summarize(data, pairs):
    summary, effects, contrasts = [], [], []
    for model in ['pooled',*METHODS]:
        group = [(m,s) for m,s in pairs if model in ('pooled',m)]
        if not group:
            continue
        for a,b,mode in product(range(2),BRANCHES,MODES):
            info = dict(model=model,matched=a,branch=b,mode=mode,groups=len(group))
            drops = {}
            for c in SETTINGS:
                vs = [data[c,m,s,a,b,mode] for m,s in group]
                total = sum(vs,Counter())
                rates = measures(total)
                eligible = total['eligible']
                summary.append(dict(condition=c,**info,n=total['n'],**rates,
                     **{k:total[k] for k in ['eligible','changed','missing','no_alternative','recovered']},
                     changed_rate=total['changed']/eligible if eligible else None,
                     unchanged_groups=sum(v['changed']==0 for v in vs)))
                if mode == 'normal':
                    continue
                for metric in ('first','last','fast'):
                    diffs = [(data[c,m,s,a,b,'normal'][metric]-v[metric])/v['n']
                             for (m,s),v in zip(group,vs,strict=True)]
                    drops[c,metric] = diffs
                    effects.append(dict(condition=c,**info,metric=metric,**describe(diffs)))
            if mode == 'normal' or a or model != 'pooled':
                continue
            for name, coefficients in CONTRASTS.items():
                if len(coefficients) != 2:
                    continue
                for metric in ('first','last'):
                    values = [sum(w*drops[c,metric][i] for c,w in coefficients.items())
                              for i in range(len(group))]
                    contrasts.append(dict(contrast=name,**info,metric=metric,**describe(values)))
    write('summary.csv',summary)
    write('effects.csv',effects)
    write('contrasts.csv',contrasts)


if __name__ == '__main__':
    summarize(*collect())
