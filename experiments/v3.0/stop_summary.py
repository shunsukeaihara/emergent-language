"""Read frozen binary-continuation evaluations without invoking the simulator."""
from collections import Counter
from itertools import product
from statistics import mean, stdev
from math import sqrt

from records import BRANCHES, RAW, SETTINGS, METHODS, cohort, read, require, source, write

ROOT = RAW/'stop'
MODES = dict(neutral=('neutral','learned','current'), blind=('neutral','blind','current'),
             oracle=('neutral','oracle','current'), initial=('neutral','learned','initial'),
             a=('a','learned','current'), b=('b','learned','current'))
FIELDS = 'n first last fast time cut silent turns recovered missed'.split()


def args(key, mode):
    signal, stop, observe = MODES[mode]
    return ['--weights',str(source(key)),'--signal',signal,'--stop',stop,
            '--observe',observe,'--eval-seed',str(key[2])]


def parse(lines, key, mode):
    require(len(lines)==6 and lines[0].split()==['config', *args(key,mode)], (key,mode))
    counts = {}
    n = SETTINGS[key[0]][0]
    for line,(a,b) in zip(lines[1:-1],product(range(2),range(2)),strict=True):
        tag,x,y,*values = line.split()
        require((tag,int(x),int(y))==('stop',a,b),line)
        v = dict(zip(FIELDS,map(int,values),strict=True))
        size = v['n']
        require(size==(640 if a else 1920)*n and min(v.values())>=0 and
                v['first']<=size and v['fast']<=v['last']<=size-v['cut'] and
                v['turns']<=v['time']<=64*size and v['time']>=64*v['cut'] and
                v['recovered']<=min(v['last'],size-v['first']) and
                v['missed']+v['last']<=size, line)
        if mode=='oracle':
            require(v['missed']==0 and v['last']+v['cut']==size and
                    v['first']+v['recovered']==v['last'] and
                    (not a or (v['fast']==size and v['time']==0)),line)
        if mode=='blind' and not a:
            require(3*v['last']<=size and 3*v['first']<=size and
                    all(v[k]%3==0 for k in ('turns','silent','time','cut')),line)
        counts[a,BRANCHES[b]] = v
    tag,cpu = lines[-1].split()
    require(tag=='complete' and 0<int(cpu)<=128e9,key)
    return counts, int(cpu)/1e9


def validate(group):
    for a,b in product(range(2),BRANCHES):
        v = {mode:r[a,b] for mode,r in group.items()}
        primary = v['neutral']
        require(primary['last'] + primary['missed'] <= v['oracle']['last'],v)
        require(all(v[m]['silent']==primary['silent'] for m in ('a','b','initial')),v)
        for r in group.values():
            require(r[a,'self']['silent']==r[a,'other']['silent'],(a,b))


def collect():
    completed, data, rows = [], {}, []
    for key,ref in cohort().items():
        c,m,s = key
        ident = dict(condition=c,model=m,seed=s)
        baseline,_ = read(key,'normal',ref)
        name = '_'.join(map(str,key))+'.txt'
        original = (RAW/'normal'/name).read_text().splitlines()
        normal = (ROOT/'normal'/name).read_text().splitlines()
        require(normal[:-1]==original[:-1] and normal[-1].split()[:3]==original[-1].split()[:3],key)
        seconds = int(normal[-1].split()[-1])/1e9
        group = {}
        for mode in MODES:
            path = ROOT/mode/name
            if path.exists():
                group[mode],cpu = parse(path.read_text().splitlines(),key,mode)
                seconds += cpu
        require(seconds<=900,key)
        completed.append(dict(**ident,cpu_s=seconds,**{m:int(m in group) for m in MODES}))
        if len(group)!=len(MODES):
            continue
        validate(group)
        for v in baseline.values():
            v['cut'] = v['message_cut']+v['dialogue_cut']
            v['missed'] = None
        for mode, counts in dict(normal=baseline,**group).items():
            for (a,b),v in counts.items():
                data[c,m,s,a,b,mode] = v
                rows.append(dict(**ident,matched=a,branch=b,mode=mode,**{k:v[k] for k in FIELDS}))
    write('stop_completion.csv',completed)
    pairs = sorted({(m,s) for c,m,s in cohort() if all(
        (d,m,s,0,'other','neutral') in data for d in SETTINGS)})
    print(Counter(r['condition'] for r in completed if all(r[m] for m in MODES)),len(pairs))
    require(pairs,'no common pairs')
    write('stop_runs.csv',rows)
    return data,pairs


def summarize(data,pairs):
    summaries, contrasts = [], []
    for c,a,b,model in product(SETTINGS,range(2),BRANCHES,['pooled',*METHODS]):
        subset = [(m,s) for m,s in pairs if model in ('pooled',m)]
        if not subset:
            continue
        ident = dict(condition=c,matched=a,branch=b,model=model,groups=len(subset))
        rates = {}
        for mode in ['normal',*MODES]:
            vs = [data[c,m,s,a,b,mode] for m,s in subset]
            metrics = {}
            for k in FIELDS[1:]:
                if vs[0][k] is None:
                    continue
                values = [v[k]/v['n'] for v in vs]
                rates[mode,k] = values
                metrics[k] = mean(values)
            summaries.append(dict(**ident,mode=mode,n=sum(v['n'] for v in vs),
                                  **{k:metrics.get(k) for k in FIELDS[1:]},
                                  last_sd=stdev(rates[mode,'last']) if len(vs)>1 else None))
        for left,right in [('normal','neutral'),('neutral','first'),('neutral','blind'),
                           ('oracle','neutral'),('neutral','initial'),('a','neutral'),
                           ('b','neutral')]:
            ref = ('neutral','first') if right=='first' else (right,'last')
            diff = [x-y for x,y in zip(rates[left,'last'],rates[ref],strict=True)]
            sd = stdev(diff) if len(diff)>1 else None
            contrasts.append(dict(**ident,contrast=left+'-'+right,mean=mean(diff),sd=sd,
                             se=sd/sqrt(len(diff)) if sd is not None else None,
                             positive=sum(x>0 for x in diff),zero=diff.count(0),
                             negative=sum(x<0 for x in diff)))
    write('stop_summary.csv',summaries)
    write('stop_contrasts.csv',contrasts)


if __name__ == '__main__':
    summarize(*collect())
