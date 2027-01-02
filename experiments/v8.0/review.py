"""Count paths at each review before releasing another training block."""
from status import read, scores, status, Path, sys
from verify import trials
from collections import Counter
import json


def review(base,t):
    lines,ev=read(base,t)
    groups=Counter()
    for key,(turns,time,reason,ok) in trials(base,t):
        i,j,x,g,k=key
        if x==g:
            groups['matched']+=ok
            groups['continued']+=time>0 or reason!=0
            continue
        groups['success']+=ok
        groups['cost']+=time
        groups['success_reissued']+=ok and len(turns)>2
        if not ok:
            groups[['silent' if len(turns)==1 else 'wrong_end','length','speech_timeout','action_timeout'][reason]]+=1
            groups['after_goal']+=any(y==g for *_,y in turns)
            groups['passed']+=any(g in path and y!=g for _,_,_,path,y in turns)
            groups['no_stop']+=reason==3 and len(turns)==1
            groups['stuck']+=any(a and len(a)>=16 and len(set(a))==1 for _,m,a,path,y in turns)
    result=scores(base,t)
    assert sum(result)==groups['success']
    groups.update(total=len(result)*1200,worst=min(result),train=int(lines[1].split()[1]))
    (base/f'{t}.review').write_text(json.dumps(groups)+'\n')
    print(base.name,t,dict(groups),flush=True)


def stagnant(base,t):
    if t<60000:
        return False
    rows=[scores(base,k) for k in range(5000,t+1,5000)]
    peak=0
    changes=[]
    for k in range(0,len(rows),4):
        block=max(map(sum,rows[k:k+4]))
        changes.append(max(0,block-peak))
        peak=max(peak,block)
    return (max(changes[-3:])<12*len(rows[0]) and
            max(map(sum,rows[-12:]))<1080*len(rows[0]))


if __name__=='__main__':
    base=Path('raw')/sys.argv[1]
    state,t,_=status(base)
    if state=='inspect':
        review(base,t)
    if t and t<120000 and t%20000==0 and stagnant(base,t) and not (base/f'{t}.continue').exists():
        print('plateau check',base,t)
        sys.exit(3)
    sys.exit(0 if status(base)[0] in ('train','confirm','analyze') else 1)
