"""Offline only. Replay dialogue costs and link every utterance to the speaker's solo policy."""
from progress import root, read, status, load
from behavior import paired
from diagnose import pathrow, dump
from measures import *
from pathlib import Path
import gzip, csv, sys
from statistics import median


def save(path, rows):
    with gzip.open(path,'wt') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def alignment(data,solo):
    records=[]
    for key,(turns,t,r,s) in data.items():
        i,j,start,g,k=key
        if start==g: continue
        for n,(x,m,a,path,y) in enumerate(turns):
            if not m: continue
            p,stops,actions,_=solo[i,x,g]
            # No executed move at timeout does not count as a STOP.
            first=int(a[0]) if a else 4 if y!=None else None
            records.append(dict(id='-'.join(map(str,key)),turn=n,i=i,j=j,x=x,g=g,m=m,a=a,y=y,
                first=p[first] if first!=None else 0,
                stop=stops[y]/10 if y!=None else 0,
                exact=actions.count(a+'4')/10 if y!=None else 0,
                own=stops[g]/10,done=s))
    return records


def summary(rows):
    by=defaultdict(list)
    for row in rows: by[row['id']].append(row)
    result=dict(sends=len(rows),dialogs=len(by))
    for field in ('first','stop','exact','own'):
        result[field]=avg(r[field] for r in rows)
        result[field+'Dialog']=avg(mean(r[field] for r in group) for group in by.values())
    return result


def compare_actions(data,solo):
    w,_,_=observations(data)
    rows=[]
    for i,x in product(agents,range(16)):
        for g,h in combinations([g for g in range(16) if x!=g],2):
            def speaker(z):
                return average([average(w[i,j,x,z]) for j in agents if j!=i])
            def mode(z):
                p=solo[i,x,z][0]
                return p.index(max(p)) if p.count(max(p))==1 else None
            u,v=mode(g),mode(h)
            group='tie' if None in (u,v) else 'same' if u==v else 'different'
            rows.append(dict(i=i,x=x,g=g,h=h,group=group,agreement=dot(speaker(g),speaker(h))))
    return rows


def history(i,step):
    base=root/str(i)
    rows=[]
    for n in range(5000,step+1,5000):
        bank=n//5000
        wins,data=read(root,i,n,n,bank+2*(bank>=2046),True)
        solo=load(base,n)
        sent=alignment(data,solo)
        # First opportunity per task limits long-episode bias.
        initial=[r for r in sent if r['turn']==0]
        first_words=defaultdict(Counter)
        for r in initial: first_words[r['i'],r['x'],r['g']][r['m']]+=1
        rows.append(dict(step=n,wins=sum(wins),selfWins=sum(s[g] for (_,x,g),(_,s,_,_) in solo.items() if x!=g),
                         firstMode=sum(max(v.values()) for v in first_words.values())/7200,
                         direct=sum(r['y']==r['g'] for r in initial)/7200,**summary(initial)))
    dump(base/'history.csv',rows)


def evaluate(i):
    base=root/str(i)
    state,step,bank=status(root,i)
    label={'reached':'analyze','unconfirmed':'confirm'}.get(state,step)
    if label==step: bank=step//5000+2*(step//5000>=2046)
    scores,data=read(root,i,label,step,bank,True)
    solo=load(base,label)
    paths=[]
    for key,v in data.items():
        row=pathrow(key,v)
        peer,pos,branch,left,right=paired(key,data) if not row['ok'] else ('','','','','')
        row.update(peer=peer,position=pos,branch=branch,left=left,right=right)
        paths.append(row)
    save(base/f'{label}.paths.gz',paths)
    task=[r for r in paths if r['x']!=r['g']]
    assert sum(r['ok'] for r in task)==sum(scores) and len(task)==7200
    failed=[r for r in task if not r['ok']]
    print(i,state,step,sum(scores),min(scores),'fail',Counter(r['end'] for r in failed),
          'silent',sum(not r['words'] for r in failed),'hit',sum(r['hit'] for r in failed),
          'cycles',Counter((r['ok'],r['escape']) for r in task if r['cycle']),
          'routes',Counter(r['route'] for r in task),flush=True)
    if state!='reached': return
    sent=alignment(data,solo)
    save(base/'aligned.gz',sent)
    pairs=compare_actions(data,solo)
    save(base/'pairs.gz',pairs)
    stats,listener=metrics(data)
    rows=[]
    for j in agents:
        for atGoal in [0,1]:
            rows.append(dict(i=j,atGoal=atGoal,**summary([r for r in sent if r['i']==j and (r['x']==r['g'])==atGoal])))
    dump(base/'agents.csv',rows)
    out=dict(id=i,step=step,wins=sum(scores),matched=sum(r['ok'] for r in paths if r['x']==r['g']),
             selfWins=sum(s[g] for (_,x,g),(_,s,_,_) in solo.items() if x!=g),
             E=mean(r['E'] for r in task),**summary(sent))
    for field in ('words','ops','symbols','T'):
        out[field]=sum(r[field] for r in task)/sum(scores)
    for group in ('same','different','tie'):
        values=[r['agreement'] for r in pairs if r['group']==group]
        out[group]=avg(values)
        out[group+'N']=len(values)
    for field in ('all_C','all_P','all_other','L','coverage','common','near_D','near_J'):
        out[field]=stats[field]
    dump(base/'outcome.csv',[out])
    print(i,[(k,round(v,4)) for k,v in out.items() if isinstance(v,float)],flush=True)
    history(i,step)


if __name__=='__main__':
    for value in sys.argv[1:]:
        evaluate(int(value))
