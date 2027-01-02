"""Separate diagnostic failures from comparisons at confirmed proficiency."""
from analyze import *
from collections import Counter


def diagnose(i):
    state,step,bank=status(root,i)
    label={'reached':'analyze','unconfirmed':'confirm'}.get(state,step)
    if label==step: bank=step//5000+2*(step//5000>=2046)
    base=root/str(i)
    scores,data=read(root,i,label,step,bank,True)
    solo=load(base,label)
    with gzip.open(base/f'{label}.paths.gz','rt') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(data)
    failed=[r for r in rows if r['x']!=r['g'] and r['ok']=='0']
    assert len(failed)==7200-sum(scores)
    signals=Counter()
    for r in failed:
        i0,j,x,g,k=map(int,r['id'].split('-'))
        turns=data[i0,j,x,g,k][0]
        signals['e'+r['end']]+=1
        signals[r['branch']]+=1
        signals['silent']+=int(r['words']=='0')
        signals['hit']+=int(r['hit']=='True')
        signals['pass']+=int(r['passed']=='True')
        signals['repeat']+=int(r['cycle']!='0')
        for pos,m,a,path,y in turns:
            if m:
                signals['moves']+=len(a)
                signals['completedResponses']+=y!=None
                signals.update(a)
                signals['noMove']+=y==pos
    matched=sum(r['x']==r['g'] and r['ok']=='1' for r in rows)
    focus=Counter((r['i'],r['j'],r['g']) for r in failed).most_common(1)
    print(i,state,step,sum(scores),signals,focus,flush=True)
    out=dict(id=i,state=state,step=step,endpoint=label,wins=sum(scores),worst=min(scores),matched=matched,
             selfWins=sum(s[g] for (_,x,g),(_,s,_,_) in solo.items() if x!=g),
             bestPairGoal='-'.join(focus[0][0]) if focus else '',concentrated=focus[0][1] if focus else 0)
    for key in 'e0 e1 e2 e3 silent hit pass repeat message response unmatched moves 0 1 2 3 completedResponses noMove'.split():
        out[key]=signals[key]
    return out


if __name__=='__main__':
    rows=[diagnose(int(i)) for i in sys.argv[1:]]
