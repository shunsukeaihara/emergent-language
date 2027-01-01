"""Read a single saved stage, pair independent populations and apply the fixed gates."""
import argparse
import hashlib
import math
from collections import defaultdict
from itertools import product
from statistics import mean, stdev

from readings import ROOT, POINTS, read_run, require, ratio, wilson, write

SEEDS = {'pilot': (599,), 'explore': range(600,616), 'verify': range(700,730)}
PERIODS = (0, 3000)


def collect(stage):
    root = ROOT/'raw'/stage
    version = (root/'version').read_bytes()
    require(version == (ROOT/'raw/pilot/version').read_bytes(), 'mixed builds')
    files = {name: digest for digest,name in map(str.split,version.decode().splitlines())}
    require({'run.sh','../v2.0/build/experiment','../v2.0/initiation.hpp',
             '../v2.0/experiment.cpp','../v2.0/simulation.hpp'} <= files.keys(), root)
    for name,digest in files.items():
        if name != '../v2.0/build/experiment':
            require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name)
    revision = (root/'environment').read_text().splitlines()[0]
    plan = list(product(SEEDS[stage],PERIODS))
    paths = {f'{s}_{k}.{ext}' for s,k in plan for ext in ['txt','status','err']}
    require(all(p.name in paths | {'version','environment'} for p in root.iterdir()),root)
    completion, training, runs, metrics, contexts = [], [], [], [], []
    for seed,k in plan:
        file = root/f'{seed}_{k}.txt'
        status, error = file.with_suffix('.status'), file.with_suffix('.err')
        reason, cpu = 'missing or interrupted', None
        if file.exists() and status.exists() and error.exists():
            code = int(status.read_text())
            err = error.read_text().strip()
            if code or err:
                reason = f'exit {code} {err}'.strip()
            else:
                t,r,m,tr,cpu = read_run(file,seed,k)
                reason = 'complete'
                training.extend(t)
                runs.extend(r)
                metrics.extend(m)
                contexts.extend(timing(seed,k,tr))
        completion.append(dict(seed=seed,k=k,revision=revision,status=reason,cpu_s=cpu))
    return completion, training, runs, metrics, contexts


def decline(values):
    for t in range(1,len(values)-1):
        if max(values[:t])-max(values[t:t+2]) >= .05-1e-12:
            return POINTS[t]
    return None


def timing(seed,k,trajectories):
    for (i,x),items in trajectories.items():
        v = dict(seed=seed,k=k,speaker=i,x=x)
        for label in ['D','B','forced_D']:
            values = [r[label] for r in items]
            v.update({label+'_initial':values[0],label+'_max':max(values),
                      label+'_final':values[-1],label+'_drop':decline(values)})
        d,b = v['D_drop'],v['B_drop']
        v['order'] = ('neither' if d is None and b is None else
                      'B_only' if d is None else 'D_only' if b is None else
                      'D_first' if d < b else 'B_first' if d > b else 'same')
        yield v


def checks(v, short):
    f = v['first']
    drop = f-v['same_first'] >= 192 if v['same_changed'] else None
    above = f >= 2752
    return dict(first=f, task=f>=3456, above=above, drop=drop,
                symbols=above and drop, joint=bool(f>=3456 and drop),
                efficient=short['fast']>=3456 and short['time']<=4*short['last'])


def decisions(runs,seeds):
    grid = {(v['seed'],v['k'],v['rounds']):v for v in runs
            if not (v['own'] or v['required'] or v['matched'])}
    for seed in seeds:
        out = dict(seed=seed)
        for k in PERIODS:
            if (seed,k,10000) in grid:
                r = checks(grid[seed,k,10000],grid[seed,k,35])
                out.update({f'{name}_{k}': value for name,value in r.items()})
        d = None
        if all(f'first_{k}' in out for k in PERIODS):
            d = out['first_3000']-out['first_0']
        yield dict(**out,difference=d,improved=None if d is None else d>=192)


def gates(rows, verify=False):
    diff = [v['difference'] for v in rows if v['difference'] is not None]
    threshold = 23 if verify else 12
    effect = sum(d>=192 for d in diff) >= threshold and sum(diff) >= 192*len(diff)
    return dict(effect=effect, **{f'joint_{k}':sum(bool(r.get(f'joint_{k}')) for r in rows)
                                 >= (27 if verify else 12) for k in PERIODS})


def measures(v):
    n = v['n']
    data = {name:v[name]/n for name in ['first','fast','time','silent','eligible',
            'message_cuts','dialogue_cuts','writes']}
    data.update(per_success=ratio(v['time'],v['last']),
                conditional=ratio(v['first'],v['eligible']),
                length=ratio(v['first_symbols'],v['eligible']),words=v['words'])
    for mode in ['all','same']:
        if v[mode+'_first'] is not None:
            data[mode+'_first'] = v[mode+'_first']/n
            data[mode+'_change'] = ratio(v[mode+'_changed'],v['eligible'])
            if v[mode+'_changed']:
                data[mode+'_drop'] = (v['first']-v[mode+'_first'])/n
    return data


def describe(values, paired=False):
    s = stdev(values) if len(values)>1 else None
    r = dict(n=len(values),mean=mean(values) if values else None,sd=s)
    if paired:
        r.update(se=s/math.sqrt(len(values)) if s is not None else None,
                 positive=sum(x>0 for x in values),zero=values.count(0),
                 negative=sum(x<0 for x in values))
    return r


def outcomes(runs,metrics):
    grouped, pairs = defaultdict(list), defaultdict(dict)
    grid = {(r['seed'],r['k'],r['rounds'],r['required'],r['matched'],r['own']):r for r in runs}
    extra = {(v['seed'],v['k'],v['rounds']):v for v in metrics}
    for (seed,k,t,req,matched,own),v in grid.items():
        row = measures(v)
        if not (req or matched or own):
            row.update({a:b for a,b in extra[seed,k,t].items() if a not in ('seed','k','rounds')})
        grouped[k,t,req,matched,own].append(row)
        if matched or own:
            continue
        if not req:
            b = grid[seed,k,t,1,0,0]
            pairs[t,f'required_minus_free_{k}'][seed] = (b['first']-v['first'])/v['n']
            for mode in ('same','all'):
                name = mode+'_drop'
                if name in row:
                    pairs[t,f'{name}_{k}'][seed] = row[name]
        if k == 3000 and (seed,0,t,req,0,0) in grid:
            base = grid[seed,0,t,req,0,0]
            pairs[t,'training_required' if req else 'training_free'][seed] = (
                v['first']-base['first'])/v['n']
            if not req:
                for name in ('C','D','L','B','D_minus_L','solved','mostly_silent','all_three'):
                    pairs[t,name][seed] = row[name]-extra[seed,0,t][name]
    summaries = []
    for (k,t,req,matched,own),rs in sorted(grouped.items()):
        summary = dict(k=k,rounds=t,required=req,matched=matched,own=own,populations=len(rs))
        for field in dict.fromkeys(f for r in rs for f in r):
            d = describe([r[field] for r in rs if r.get(field) is not None])
            summary[field], summary[field+'_sd'] = d['mean'],d['sd']
            if d['n'] != len(rs):
                summary[field+'_n'] = d['n']
        summaries.append(summary)
    contrasts = [dict(rounds=t,contrast=name,**describe(list(vals.values()),True),
                      **{str(s):d for s,d in vals.items()}) for (t,name),vals in sorted(pairs.items())]
    return summaries, contrasts


def report(rows,verify):
    result = gates(rows,verify)
    for key in ['improved',*[f'{name}_{k}' for k in PERIODS for name in
                  ('task','above','drop','symbols','joint','efficient')]]:
        passed = sum(v.get(key) is True for v in rows)
        print(key,passed,'/',len(rows),wilson(passed,len(rows)) if verify else '')
    print('Criteria',result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=SEEDS)
    parser.add_argument('--require-pass',action='store_true')
    args = parser.parse_args()
    stage = args.stage
    completion,training,runs,metrics,contexts = collect(stage)
    complete = [v for v in completion if v['status']=='complete']
    print(stage,len(complete),'/',len(completion),'CPU s',sum(v['cpu_s'] for v in complete))
    if stage == 'pilot':
        require(len(complete)==2 and not args.require_pass,completion)
        require([v for v in metrics if v['rounds']==0][0] | {'k':3000} ==
                [v for v in metrics if v['rounds']==0][1], 'initial state mismatch')
        return
    rows = list(decisions(runs,SEEDS[stage]))
    result = report(rows,stage=='verify')
    if args.require_pass:
        if stage != 'explore' or not any(result.values()):
            raise SystemExit('Independent verification gate closed')
        return
    summaries, paired = outcomes(runs,metrics)
    if stage == 'verify':
        previous = gates(list(decisions(collect('explore')[2],SEEDS['explore'])))
        print('Confirmatory results', {k:v for k,v in result.items() if previous[k]})
    for name,table in [('completion',completion),('training',training),('runs',runs),
                       ('metrics',metrics),('timing',contexts),('summary',summaries),
                       ('contrasts',paired),('decisions',rows)]:
        if table:
            fields = dict.fromkeys(k for r in table for k in r)
            write(ROOT/f'{stage}_{name}.csv',[fields | r for r in table])


if __name__ == '__main__':
    main()
