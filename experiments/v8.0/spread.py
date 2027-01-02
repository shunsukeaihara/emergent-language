"""Prospective equal-frequency comparison on adjacent training requests."""
from verify import stream, Path, Counter, read, sys
from collections import defaultdict
from itertools import combinations
from statistics import mean
from math import comb
import gzip
import json
from measures import dist


def interval(base,t):
    lines,ev=read(base,t)
    n=max(i for i,j,m in ev)+1
    total=Counter()
    speakers=defaultdict(Counter)
    listeners=defaultdict(Counter)
    success=defaultdict(Counter)
    count=0
    for line in stream(base/f'{t}.first.zst'):
        i,j,x,g,m,y,c=line.split()
        i,j,x,g,y,c=map(int,(i,j,x,g,y,c))
        count+=c
        if dist(x,g)!=1:
            continue
        total[x,g,i]+=c
        if m=='2' or not m.endswith('2'):
            continue
        k=x,g,m[:-1].translate(str.maketrans('01','ab'))
        speakers[k][i]+=c
        listeners[k][j]+=c
        if y==g:
            success[k][j]+=c
    assert count==n*16*(32 if t==32 else 5000)
    return n,total,speakers,listeners,success


def compare(before,after,out):
    n,total,speakers,listeners,success=before
    _,future,new,_,_=after
    grouped=defaultdict(list)
    words=Counter()
    result=Counter()
    for key,users in speakers.items():
        x,g,m=key
        next_users=new.get(key,Counter())
        words[x,g]+=1
        observed=listeners[key]
        correct=success[key]
        rate=mean(correct[j]/c for j,c in observed.items())
        ids=[i for i in range(n) if total[x,g,i] and future[x,g,i]]
        delta=(mean(next_users[i]/future[x,g,i]-users[i]/total[x,g,i] for i in ids)
               if ids else None)
        freq=sum(users.values())
        print(x,g,m,freq,len(users),len(observed),n-len(observed),len(correct),
              sum(correct.values()),rate,len(ids),delta,int(not next_users),file=out)
        if ids:
            grouped[x,g,freq].append((len(correct),delta,len(users),sum(correct.values()),not next_users))
    result['all']=sum(comb(k,2) for k in words.values())
    for values in grouped.values():
        # Equal listener counts are excluded, including pairs of rare failures.
        buckets=defaultdict(list)
        for v in values:
            buckets[v[0]].append(v)
        result['ties']+=sum(comb(len(b),2) for b in buckets.values())
        for lo,hi in combinations(sorted(buckets),2):
            for a in buckets[lo]:
                for b in buckets[hi]:
                    result['pairs']+=1
                    result['wins']+=b[1]>a[1]
                    result['equal']+=b[1]==a[1]
                    result['speaker_difference']+=b[2]-a[2]
                    result['hit_difference']+=b[3]-a[3]
                    result['lost_high']+=b[4]
                    result['lost_low']+=a[4]
    return result


def spread(base,end):
    old=interval(base,5000)
    total=Counter()
    for t in range(10000,end+1,5000):
        new=interval(base,t)
        with gzip.open(base/f'{t-5000}.spread.gz','wt') as out:
            result=compare(old,new,out)
        total.update(result)
        old=new
    p=total['pairs']
    total['fraction']=(total['wins']+.5*total['equal'])/p if p else None
    total['excluded']=1-p/total['all'] if total['all'] else None
    (base/f'{end}.spread.json').write_text(json.dumps(total)+'\n')
    print(base,end,total)


if __name__=='__main__':
    spread(Path('raw')/sys.argv[1],int(sys.argv[2]))
