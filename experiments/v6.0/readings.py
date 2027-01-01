"""Parse one completed run. All reported rates use a population as one replicate."""
import hashlib
import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'v2.0'))
from summarize import FIELDS, require, write

POINTS = (0,35,100,300,1000,3000,5000,7000,10000)
STAGES = {'pilot': ((799,), (2,9)), 'explore': (range(800,808),(2,3,5,9)),
          'verify': (range(900,916),(2,9))}
COLUMNS = FIELDS + ['message_cuts','dialogue_cuts']


def args(seed,n,points):
    return (f'rnn independent none 1 {n} 1 0 {seed} --max-message 16 --max-time 64 '
            '--counts --balanced-partners --streams trial --reinstruct 1 --eval-initial '
            '--peer-probe --replay-all --replay-same --curve').split()+list(map(str,points[1:]))


def read_run(path,seed,n,points=POINTS):
    lines = [line.split() for line in reversed(path.read_text().splitlines())]
    def take(*key):
        start = list(map(str,key))
        require(lines and lines[-1][:len(start)] == start,(path,key,lines[-1:]))
        return lines.pop()[len(start):]

    require(take('config') == args(seed,n,points),path)
    training, runs, directions, probes = [], [], [], []
    pairs = [(i,j) for i,j in product(range(n),repeat=2) if i!=j]
    prev, exposures = Counter(), Counter()
    for t in points:
        key = dict(seed=seed,size=n,rounds=t)
        trials = 16*n*t
        fields = take('point',t,trials)
        time,wins,payoff,grad,update,reward,messages,symbols,writes,dg,du,dist,ns = [
            int(a) if k in (0,1,6,7,8,12) else float(a) for k,a in enumerate(fields)]
        steps = t-prev['t']
        mc,ac = map(int,take('cuts'))
        require(0 <= wins-prev['wins'] <= 16*n*steps and
                0 <= mc-prev['mc'] and 0 <= ac-prev['ac'] and wins+mc+ac<=trials and
                0 <= messages <= symbols and writes>=0 and
                time == prev['time']+writes+symbols <= 64*trials and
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
                denom = (640 if matched else 1920)//(n-1)
                require(row['n']==denom and min(row.values())>=0 and
                        row['first']<=denom and row['fast']<=row['last']<=denom and
                        row['last']+row['message_cuts']+row['dialogue_cuts']<=denom and
                        row['time']<=64*denom and row['silent']<=denom and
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
            require(sums['n']==(640 if matched else 1920)*n,key)
            runs.append(dict(**key,matched=matched,own=own,**sums))
        exp = list(map(int,take('experience',0)))
        require(exp[::2]==[32*t]*n and len(exp)==2*n and min(exp[1::2])>=0,key)
        for i,j in pairs:
            count,lo,hi,received = map(int,take('contact',i,j))
            require(count==16*t//(n-1) and lo==t//(n-1) and hi==math.ceil(t/(n-1))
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
    eligible,same,correct,other,other_correct = map(int,take('peers'))
    require(base['first']<=eligible<=base['n']-base['silent'] and
            all(0<=x<=eligible for x in (same,correct,other,other_correct)) and
            (n>2 or (other==other_correct==0)),key)
    probe = dict(**key,eligible=eligible,same_listener=same,same_correct=correct,
                 other_listener=other if n>2 else None,other_correct=other_correct if n>2 else None)
    for mode,tag in enumerate(['all','length']):
        total,first,last,target,changed,missing,fixed = map(int,take('replay',mode))
        require(total==base['n'] and 0<=first<=eligible and 0<=last<=total-base['silent'] and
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
    root = ROOT/'raw'/stage
    version = (root/'version').read_bytes()
    require(version==(ROOT/'raw/pilot/version').read_bytes(),'mixed builds')
    files = {name:digest for digest,name in map(str.split,version.decode().splitlines())}
    require({'run.sh','../v2.0/build/experiment','../v2.0/partners.hpp',
             '../v2.0/experiment.cpp','../v2.0/simulation.hpp'}<=files.keys(),root)
    for name,digest in files.items():
        if name!='../v2.0/build/experiment':
            require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name)
    revision = (root/'environment').read_text().splitlines()[0]
    plan = list(product(*STAGES[stage]))
    allowed = {f'{s}_{n}.{ext}' for s,n in plan for ext in ('txt','status','err')}
    require(all(p.name in allowed|{'version','environment'} for p in root.iterdir()),root)
    tables = dict(completion=[],training=[],runs=[],directions=[],probes=[])
    for seed,n in plan:
        file = root/f'{seed}_{n}.txt'
        status, error = file.with_suffix('.status'), file.with_suffix('.err')
        reason, cpu = 'missing or interrupted',None
        if all(p.exists() for p in (file,status,error)):
            code,err = int(status.read_text()),error.read_text().strip()
            if code or err:
                reason=f'exit {code} {err}'.strip()
            else:
                *parts,cpu = read_run(file,seed,n)
                for name,rows in zip(('training','runs','directions','probes'),parts,strict=True):
                    tables[name].extend(rows)
                reason='complete'
        tables['completion'].append(dict(seed=seed,size=n,revision=revision,status=reason,cpu_s=cpu))
    return tables
