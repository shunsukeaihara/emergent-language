"""Offline aggregation and predeclared decisions. No simulator invocation."""
import argparse
from collections import defaultdict
from fractions import Fraction
from math import sqrt
from statistics import mean, stdev

from readings import ROOT, STAGES, collect, require, write


def ratio(x,y):
    return x/y if y else None


def fraction(row):
    return Fraction(row['last'],row['n'])


def classify(final,short,probe):
    drop = final['last']-probe['length_last']
    content = drop*20 >= final['n'] if probe['length_changed'] else None
    task = fraction(final) >= Fraction(9,10)
    return dict(task=task,content=content,joint=bool(task and content),
                efficient=short['fast']*10>=9*short['n'] and short['time']<=4*short['last'])


def decisions(tables,stage):
    rows = {(r['seed'],r['size'],r['rounds']):r for r in tables['runs']
            if r['own']==r['matched']==0}
    probes = {(p['seed'],p['size']):p for p in tables['probes']}
    seeds,sizes = STAGES[stage]
    for seed in seeds:
        result = dict(seed=seed)
        for n in sizes:
            key = seed,n,10000
            if key in rows:
                v = rows[key]
                outcome = classify(v,rows[seed,n,35],probes[seed,n])
                result[f'last_{n}']=v['last']
                result.update({f'{k}_{n}':x for k,x in outcome.items()})
        d = None
        if (seed,9,10000) in rows and (seed,2,10000) in rows:
            d = fraction(rows[seed,9,10000])-fraction(rows[seed,2,10000])
        yield dict(**result,difference=d,increase=None if d is None else 20*d>=1,
                   decrease=None if d is None else 20*d<=-1)


def gates(rows,verify=False):
    need = 12 if verify else 6
    diff = [v['difference'] for v in rows if v['difference'] is not None]
    result = {}
    for name,sign in [('increase',1),('decrease',-1)]:
        result[name] = (sum(20*sign*d>=1 for d in diff)>=need and
                        20*sign*sum(diff)>=len(diff))
    result['joint_9'] = sum(bool(r.get('joint_9')) for r in rows)>=need
    return result


def stats(values):
    sd = stdev(values) if len(values)>1 else None
    return dict(n=len(values),mean=mean(values) if values else None,sd=sd,
                se=sd/sqrt(len(values)) if sd is not None else None)


def measures(row):
    n = row['n']
    out = {key:row[key]/n for key in ['first','last','fast','time','silent','turns']}
    out['per_success'] = ratio(row['time'],row['last'])
    out['cuts'] = (row['message_cuts']+row['dialogue_cuts'])/n
    return out


def metrics(tables):
    stored = defaultdict(dict)
    for r in tables['runs']:
        group = stored[r['seed'],r['size'],r['rounds']]
        if not r['matched'] and not r['own']:
            group.update(measures(r))
        elif r['matched'] and not r['own']:
            group.update(matched=r['last']/r['n'],matched_silent=r['silent']/r['n'],
                         matched_time=r['time']/r['n'])
        elif not r['matched']:
            group.update(self_first=r['first']/r['n'],self_last=r['last']/r['n'])
    directions = defaultdict(list)
    for d in tables['directions']:
        directions[d['seed'],d['size']].append(fraction(d))
    for p in tables['probes']:
        seed,n = p['seed'],p['size']
        group = stored[seed,n,10000]
        directions_n = directions[seed,n]
        passed = sum(f>=Fraction(9,10) for f in directions_n)
        group.update(direction_rate=passed/len(directions_n),all_pass=int(passed==len(directions_n)),
                     min_direction=float(min(directions_n)))
        for key in ['same_listener','same_correct','other_listener','other_correct']:
            group[key] = ratio(p[key],p['eligible']) if p[key] is not None else None
        if group['other_listener'] is not None:
            group['listener_gap']=group['same_listener']-group['other_listener']
        for mode in ('all','length'):
            group[mode+'_change'] = ratio(p[mode+'_changed'],p[mode+'_target'])
            for k in ('first','last'):
                v = p[mode+'_'+k]/(1920*n)
                group[mode+'_'+k] = v
                group[mode+'_'+k+'_drop'] = group[k]-v if p[mode+'_changed'] else None
    return stored


def summaries(tables):
    grouped = defaultdict(list)
    pairs = defaultdict(dict)
    for (seed,n,t),values in sorted(metrics(tables).items()):
        grouped[n,t].append(values)
        for field,value in values.items():
            if value is not None:
                pairs[t,field,n][seed] = value
    summary,contrasts = [],[]
    for (n,t),rows in grouped.items():
        out = dict(size=n,rounds=t,populations=len(rows))
        for field in dict.fromkeys(x for r in rows for x in r):
            desc = stats([r[field] for r in rows if r.get(field) is not None])
            out[field],out[field+'_sd'] = desc['mean'],desc['sd']
            if desc['n']!=len(rows):
                out[field+'_n']=desc['n']
        summary.append(out)
    for (t,name,n),values in sorted(pairs.items()):
        ref = pairs.get((t,name,2))
        if n==2 or not ref:
            continue
        d = {str(seed):values[seed]-ref[seed] for seed in sorted(values.keys() & ref.keys())}
        xs = list(d.values())
        contrasts.append(dict(rounds=t,metric=name,size=n,**stats(xs),
                              positive=sum(x>0 for x in xs),zero=xs.count(0),
                              negative=sum(x<0 for x in xs),**d))
    return summary,contrasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=STAGES)
    parser.add_argument('--require-pass',action='store_true')
    args = parser.parse_args()
    stage = args.stage
    tables = collect(stage)
    plan = tables['completion']
    finished = [r for r in plan if r['status']=='complete']
    print(stage,len(finished),'/',len(plan),'CPU s',sum(r['cpu_s'] for r in finished))
    if stage=='pilot':
        require(len(finished)==2 and not args.require_pass,plan)
        return
    rows = list(decisions(tables,stage))
    result = gates(rows,stage=='verify')
    for name in ('increase','decrease','joint_9'):
        print(name,sum(bool(v.get(name)) for v in rows),'/',len(rows))
    print('Criteria',result)
    if args.require_pass:
        if stage!='explore' or not any(result.values()):
            raise SystemExit('Independent verification gate closed')
        return
    if stage=='verify':
        prev = gates(list(decisions(collect('explore'),'explore')))
        print('Confirmation',{k:v for k,v in result.items() if prev[k]})
    tables['summary'],tables['contrasts'] = summaries(tables)
    for v in rows:
        if v['difference'] is not None:
            v['difference']=float(v['difference'])
    tables['decisions'] = rows
    for name,table in tables.items():
        if table:
            fields = dict.fromkeys(k for row in table for k in row)
            write(ROOT/f'{stage}_{name}.csv',[fields|r for r in table])


if __name__ == '__main__':
    main()
