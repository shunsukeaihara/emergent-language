"""Replay all turns. Trial keys are relative to one immutable trace header."""
from verify import trials, Path, sys, Counter
from diagnose import pathrow, dist
from behavior import classify
from collections import defaultdict
from itertools import combinations
from statistics import mean
import gzip
import json


def summarize(base,label):
    data=dict(trials(base,label))
    summary={}
    examples={}
    bytask=defaultdict(list)
    for key,(_,_,_,ok) in data.items():
        if ok:
            bytask[key[2:4]].append(key)
    with gzip.open(base/f'{label}.paths.gz','wt') as paths:
        for match in (False,True):
            c=Counter()
            tokens=Counter()
            dialogs=Counter()
            actions=Counter()
            for key,value in data.items():
                i,j,x,g,k=key
                if match!=(x==g):
                    continue
                turns,t,r,ok=value
                row=pathrow(key,value)
                name=classify(row)
                cat=f'{name}_{ok}'
                c[cat]+=1
                examples.setdefault(f'{int(match)}_{cat}',row['id'])
                c['trials']+=1
                c['wins']+=ok
                c['cost']+=t
                c['moves']+=row['ops']
                c['symbols']+=row['symbols']
                c['sent']+=row['words']
                c['dialogues_with_word']+=bool(row['words'])
                c[f'end{r}_{ok}']+=1
                c[f'initial_EOS_{ok}']+=not r and not t
                c[f'after_goal_{ok}']+=row['hit'] and (not ok or row['resumed'])
                c[f'passed_{ok}']+=row['passed']
                c[f'cycled_{ok}']+=bool(row['cycle'])
                c[f'immediate_stop_{ok}']+=row['zero']
                words=[m for p,m,a,path,y in turns if m]
                tokens.update(words)
                dialogs.update(set(words))
                for p,m,a,path,y in turns:
                    if m:
                        actions.update(a)
                        c['stops']+=y is not None
                        c['stop_without_move']+=y is not None and not a
                        c['goal_reissues']+=p==g
                row['class']=name
                if not ok:
                    choices=bytask[x,g]
                    if choices:
                        other=min(choices,key=lambda b:(b[:2]!=key[:2],b[1]!=j,b[0]!=i))
                        row['other']=other
                        for at,(a,b) in enumerate(zip(turns,data[other][0])):
                            if a!=b:
                                row['branch']=[at,'word' if a[1]!=b[1] else 'response']
                                break
                        c['same_pair' if other[:2]==key[:2] else 'other_pair']+=1
                    else:
                        c['unmatched']+=1
                print(json.dumps(row,separators=(',',':')),file=paths)
            assert c['same_pair']+c['other_pair']+c['unmatched']==c['trials']-c['wins']
            summary[str(int(match))]=dict(c,actions=actions)
            with gzip.open(base/f'{label}.{int(match)}.words.gz','wt') as out:
                for m,n in tokens.most_common():
                    print(m,n,dialogs[m],file=out)
    summary['examples']=examples
    if str(label).startswith('analyze-'):
        summary['vocabulary']=vocabulary(data)
    (base/f'{label}.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(base.name,label,summary['0'],flush=True)


def agree(left,right):
    # Denominators include failed or absent transmissions.
    hits=sum(n*(right[m]-(left is right)) for m,n in left.items() if m is not None)
    total=sum(left.values())*(sum(right.values())-(left is right))
    return hits/total if total else None


def vocabulary(data):
    words,hits,speaker,listen=[defaultdict(Counter) for _ in range(4)]
    groups=defaultdict(list)
    for (i,j,x,g,k),(turns,t,r,s) in data.items():
        p,m,a,path,y=turns[0]
        groups[dist(x,g)].append((t,s,sum(bool(z[1]) for z in turns),
                                  sum(len(z[2] or '') for z in turns)))
        if dist(x,g)!=1:
            continue
        words[x,g,i,j][m]+=1
        speaker[x,g,i][m]+=1
        hits[x,g,i,j][m if y==g else None]+=1
        if m:
            listen[x,m,j][y,g]+=1
    n=1+max(k[2] for k in speaker)
    agents=range(n)
    dirs=[(i,j) for i in agents for j in agents if i!=j]
    metrics=defaultdict(list)
    for x in range(16):
        goals=[g for g in range(16) if dist(x,g)==1]
        for g in goals:
            for i in agents:
                w=speaker[x,g,i]
                same=agree(w,w)
                metrics['C'].append(same)
                metrics['D'].append(same-mean(agree(w,speaker[x,h,i]) for h in goals if h!=g))
            for i,j in combinations(agents,2):
                metrics['P'].append(agree(speaker[x,g,i],speaker[x,g,j]))
            for (i,j),(a,b) in combinations(dirs,2):
                if i!=a and j!=b:
                    v=agree(hits[x,g,i,j],hits[x,g,a,b])
                    metrics['J'].append(v)
                    metrics['swap' if (i,j)==(b,a) else 'other'].append(v)
    for x,m in {(x,m) for x,m,j in listen}:
        for j in agents:
            for k in range(j,n):
                a,b=listen[x,m,j],listen[x,m,k]
                total=sum(a.values())*(sum(b.values())-(j==k))
                tag='within' if j==k else 'L'
                metrics[tag+'_missing'].append(total==0)
                if not total:
                    continue
                counts=Counter()
                for (y,g),u in a.items():
                    for (z,h),v in b.items():
                        kind=('unfinished' if None in (y,z) else 'different' if y!=z else
                              'correct' if y==g==h else 'wrong' if y!=g and z!=h else 'mixed')
                        counts[kind]+=u*(v-(j==k and (y,g)==(z,h)))
                assert sum(counts.values())==total
                metrics[tag].append(1-(counts['unfinished']+counts['different'])/total)
                for kind in ('unfinished','correct','wrong','mixed','different'):
                    metrics[tag+'_'+kind].append(counts[kind]/total)
    result={k:[mean(v),len(v)] for k,v in metrics.items()}
    for d,rows in groups.items():
        cost,wins,words,moves=map(sum,zip(*rows))
        result[f'distance_{d}']=[len(rows),wins,cost,words,moves,cost-moves,cost/wins if wins else None]
    return result


if __name__=='__main__':
    for arg in sys.argv[1:]:
        base=Path(arg).parent
        summarize(base,Path(arg).stem)
