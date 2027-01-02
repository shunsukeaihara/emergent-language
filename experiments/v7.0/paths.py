"""Post-hoc diagnostic partitions. Never used to select trained weights."""
from analyze import *
from failures import diagnose


def partition(r):
    if not r['words']:
        return 'no_delivery'
    if r['cycle']:
        return 'cycle_'+r['escape']
    if r['resumed']:
        return 'resend_at_goal'
    if r['passed']:
        return 'pass_goal'
    if r['route']=='return':
        return 'other_revisit'
    if not r['ok']:
        return 'remaining_failure'
    if r['excess']:
        return 'detour'
    return 'short_one' if r['words']==1 else 'short_chain'


def process(i):
    out=diagnose(i)
    base=root/str(i)
    label=out['endpoint']
    step=out['step']
    bank={'confirm':2046,'analyze':2047}.get(label,step//5000+2*(step//5000>=2046))
    _,data=read(root,i,label,step,bank,True)
    solo=load(base,label)
    groups=Counter()
    examples={}
    pred=copy=completed=0
    for (_,x,g),(_,s,_,p) in solo.items():
        if p and x!=g:
            completed+=10-s[None]
            copy+=s[g]
            pred+=s[p.index(max(p))]
    out.update(completed=completed,copy=copy,predicted=pred)
    for key,value in data.items():
        r=pathrow(key,value)
        group=partition(r)
        acc=(r['x']==r['g'],group,r['ok'])
        groups[acc]+=1
        examples.setdefault(acc,r['id'])
    assert sum(groups.values())==7680
    stats=[dict(id=i,matched=int(m),group=g,ok=s,n=n,example=examples[m,g,s])
           for (m,g,s),n in sorted(groups.items())]
    # Summaries for diagnostics only, including incomplete and off-target responses.
    records=alignment(data,solo)
    save(base/'diagnostic.gz',records)
    sub=[r for r in records if r['x']!=r['g']]
    out.update(summary(sub))
    out['afterGoal']=len(records)-len(sub)
    out['noDelivery']=7200-len({r['id'] for r in records})
    out['cycleSuccess']=sum(n for (m,g,s),n in groups.items() if not m and g.startswith('cycle') and s)
    out['sameWordsExit']=groups[False,'cycle_response',1]
    out['TperWin']=sum(v[1] for k,v in data.items() if k[2]!=k[3])/max(out['wins'],1)
    out['E']=mean(v[3]*(1+dist(k[2],k[3]))/max(v[1],1) for k,v in data.items() if k[2]!=k[3])
    dump(base/'partition.csv',stats)
    dump(base/'endpoint.csv',[out])


if __name__=='__main__':
    if len(sys.argv)>1:
        for n in sys.argv[1:]: process(int(n))
    else:
        for name in ('endpoint','partition'):
            rows=[]
            for n in range(1,17):
                base=root/str(n)
                if not base.exists(): continue
                state,step,_=status(root,n)
                assert state in ('inspect','unconfirmed','reached')
                with (base/(name+'.csv')).open() as f:
                    group=list(csv.DictReader(f))
                assert all(int(r['id'])==n for r in group)
                if name=='endpoint':
                    assert int(group[0]['step'])==step
                rows.extend(group)
            dump(Path(name+'.csv'),rows)
