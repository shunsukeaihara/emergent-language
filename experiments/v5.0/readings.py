"""Parse one completed run. All reported rates use a population as one replicate."""
import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent/'v2.0'))
sys.path.append(str(ROOT.parent/"v4.0"))
from summarize import FIELDS, require, write
from vocabulary import alignment
from provenance import check_version

POINTS = (0,35,100,300,1000,3000,5000,7000,10000)
LONG_POINTS = POINTS + (15000,20000,25000,30000,35000,40000)
STAGES = {'pilot': ([1199],[2,4],[10,64]), 'explore': (range(1200,1208),[2,4],[10,64]),
          'verify': (range(1100,1116),[2,4],[10])}
COLUMNS = FIELDS + ['message_cuts','dialogue_cuts']


def args(seed,side,limit,points, replay=True):
    probes = "--directions --replay-all --replay-same " if replay else ""
    return (f'rnn independent none 1 3 1 0 {seed} --side {side} --max-message 16 --max-time {limit} '
            '--counts --balanced-partners --streams trial --reinstruct 1 --eval-initial '
            f'--words {probes}--curve').split()+list(map(str,points[1:]))


def read_run(path,seed,side,limit,points=POINTS,replay=True):
    n,states = 3,side**2
    repeats = 2560//states**2
    # Full traces are exported and checked against the final evaluation by full_log.py.
    with path.open() as source:
        config = source.readline().split()
        traced = '--trace-final' in config
        lines = [line.split() for line in source if not (traced and line.startswith('trace '))]
    lines.reverse()
    def take(*key):
        start = list(map(str,key))
        require(lines and lines[-1][:len(start)] == start,(path,key,lines[-1:]))
        return lines.pop()[len(start):]

    expected = args(seed,side,limit,points,replay)
    if traced:
        expected.insert(expected.index('--curve'),'--trace-final')
    require(config == ['config',*expected],path)
    training, runs, directions, probes = [], [], [], []
    pairs = [(i,j) for i,j in product(range(n),repeat=2) if i!=j]
    prev, exposures = Counter(), Counter()
    for t in points:
        key = dict(seed=seed,side=side,limit=limit,rounds=t)
        trials = 16*n*t
        fields = take('point',t,trials)
        time,wins,payoff,grad,update,reward,messages,symbols,writes,dg,du,dist,ns = [
            int(a) if k in (0,1,6,7,8,12) else float(a) for k,a in enumerate(fields)]
        steps = t-prev['t']
        mc,ac = map(int,take('cuts'))
        require(0 <= wins-prev['wins'] <= 16*n*steps and
                0 <= mc-prev['mc'] and 0 <= ac-prev['ac'] and wins+mc+ac<=trials and
                0 <= messages <= symbols and writes>=0 and
                time == prev['time']+writes+symbols <= limit*trials and
                abs(reward)<=16*n*steps+1e-6 and ns>prev['ns'] and
                all(math.isfinite(x) and x>=0 for x in (dist,dg,du)) and
                math.isclose(dg,3600*du,abs_tol=1e-7),key)
        for name,total,delta in [('payoff',payoff,reward),('grad',grad,dg),('update',update,du)]:
            require(math.isfinite(total) and math.isclose(total-prev[name],delta,
                                                         rel_tol=1e-8,abs_tol=1e-7),key)
            prev[name]=total
        for name,val in dict(t=t,wins=wins,time=time,mc=mc,ac=ac,ns=ns).items():
            prev[name]=val

        by_pair = {}
        for matched,own in product((0,1),repeat=2):
            sums = Counter()
            for i,j in pairs:
                row = dict(zip(COLUMNS,map(int,take('eval',matched,own,i,j)),strict=True))
                denom = (states*repeats if matched else 2560-states*repeats)//(n-1)
                require(row['n']==denom and min(row.values())>=0 and
                        row['first']<=denom and row['fast']<=row['last']<=denom and
                        row['last']+row['message_cuts']+row['dialogue_cuts']<=denom and
                        row['time']<=limit*denom and row['silent']<=denom and
                        row['empty']<=row['turns']<=row['time'] and
                        row['unchanged']<=row['turns'],(key,i,j,row))
                if not matched:
                    require(max(row['first'],row['last'])<=denom-row['silent'],key)
                else:
                    require(min(row['first'],row['last'])>=row['silent'],key)
                if own:
                    require(row['silent']==by_pair[matched,i,j]['silent'],key)
                else:
                    by_pair[matched,i,j] = row
                sums.update(row)
            require(sums['n']==(states*repeats if matched else 2560-states*repeats)*n,key)
            runs.append(dict(**key,matched=matched,own=own,**sums))
        exp = list(map(int,take('experience',0)))
        require(exp[::2]==[32*t]*n and len(exp)==2*n and min(exp[1::2])>=0,key)
        for i,j in pairs:
            count,lo,hi,received = map(int,take('contact',i,j))
            require(count==16*t//(n-1) and lo==8*t//states**2 and hi==math.ceil(8*t/states**2)
                    and 0<=received-exposures[i,j]<=16*steps//(n-1),(key,i,j))
            exposures[i,j]=received
            if t==points[-1]:
                directions.append(dict(**key,speaker=i,listener=j,assigned=count,received=received,
                                       **by_pair[0,i,j]))
        training.append(dict(**key,trials=trials,wins=wins,time=time,received=sum(exposures.values()),
                             message_cuts=mc,dialogue_cuts=ac,choices=sum(exp[1::2]),
                             interval_trials=16*n*steps,messages=messages,symbols=symbols,writes=writes,
                             reward=reward/(16*n*steps) if steps else None,
                             grad_rms=math.sqrt(dg/(n*steps)) if steps else None,
                             update_rms=math.sqrt(du/(n*steps)) if steps else None,
                             displacement=math.sqrt(dist/n),cpu_s=ns/1e9))

    base = runs[-4]
    words = {(i,x,g):Counter() for i,x,g in product(range(3),range(states),range(states)) if x!=g}
    while lines and lines[-1][0]=='word':
        i,x,g,w,count = take('word')
        counts = words[int(i),int(x),int(g)]
        require(w not in counts and int(count)>0 and
                (w in ('.','!') or (set(w)<=set('ab') and len(w)<=min(16,limit))),key)
        counts[w] = int(count)
    require(all(c.total()==repeats for c in words.values()) and
            sum(c['.'] for c in words.values())==base['silent'],key)
    eligible = base['n']-base['silent']-sum(c['!'] for c in words.values())
    scores = alignment(words,states)
    probe = dict(**key,eligible=eligible,A01=scores[0],A02=scores[1],A12=scores[2],A=min(scores),
                 success=100*base['last']/base['n'])
    for mode,tag in enumerate(['all','length'] if replay else []):
        totals = Counter()
        drops = []
        for row in directions:
            i,j = row['speaker'],row['listener']
            data = dict(zip(['n','last','target','changed','missing','fixed'],
                            map(int,take('direction',mode,i,j)),strict=True))
            totals.update(data)
            require(data['n']==row['n'] and min(data.values())>=0 and
                    data['last']<=row['n']-row['silent'] and
                    abs(data['last']-row['last'])<=data['changed'] and
                    data['changed']+data['missing']+data['fixed']<=data['target'],key)
            drops.append(100*(row['last']-data['last'])/row['n'])
            row.update({tag+'_'+k:v for k,v in data.items() if k!='n'})
            row[tag+'_drop'] = drops[-1]
        probe[tag+'_min'] = min(drops)
        probe[tag+'_mean'] = 100*(base['last']-totals['last'])/base['n']
        total,first,last,target,changed,missing,fixed = map(int,take('replay',mode))
        require(list(totals.values())==[total,last,target,changed,missing,fixed] and total==base['n'] and 0<=first<=eligible and 0<=last<=total-base['silent'] and
                min(changed,missing,fixed)>=0 and changed+missing+fixed<=target and
                target>=eligible and max(abs(first-base['first']),abs(last-base['last']))<=changed and
                (mode or not fixed),key)
        probe.update({tag+'_'+k:v for k,v in dict(first=first,last=last,target=target,
                     changed=changed,missing=missing,no_alternative=fixed).items()})
    probes.append(probe)
    end, = map(int,take('end','curve'))
    require(not lines and ns<=end<=900*10**9,path)
    return training,runs,directions,probes,end/1e9


def collect(stage):
    long_run = stage == 'long'
    points = LONG_POINTS if long_run else POINTS
    reference = ROOT/'build'/f'{stage}-version' if long_run else None
    root = ROOT/'raw'/stage
    revision = check_version(root, 'partners.hpp', reference=reference)
    # The recorded 40k study predates the switch to ordinary evaluations only.
    replay = not long_run or revision == 'cfcb25b734b47305fe2c188c8161a1e5cd231c16'
    limits = [64,128]
    plan = list(product(range(1200,1208),[4],limits) if long_run else product(*STAGES[stage]))
    allowed = {f'{s}_{side}_{limit}.{ext}' for s,side,limit in plan for ext in ('txt','status','err')}
    require(all(p.name in allowed|{'version','environment'} for p in root.iterdir()),root)
    tables = dict(completion=[],training=[],runs=[],directions=[],probes=[])
    for seed,side,limit in plan:
        file = root/f'{seed}_{side}_{limit}.txt'
        status, error = file.with_suffix('.status'), file.with_suffix('.err')
        reason, cpu = 'missing or interrupted',None
        if all(p.exists() for p in (file,status,error)):
            code,err = int(status.read_text()),error.read_text().strip()
            if code or err:
                reason=f'exit {code} {err}'.strip()
            else:
                *parts,cpu = read_run(file,seed,side,limit,points,replay=replay)
                for name,rows in zip(('training','runs','directions','probes'),parts,strict=True):
                    tables[name].extend(rows)
                reason='complete'
        tables['completion'].append(dict(seed=seed,side=side,limit=limit,revision=revision,status=reason,cpu_s=cpu))
    return tables
