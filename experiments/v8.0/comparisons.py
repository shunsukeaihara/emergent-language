"""Only group-level data enter comparisons. Incomplete cells retain bounds."""
from itertools import product
from statistics import mean
from pathlib import Path
import csv


def outcomes(root):
    rows=list(csv.DictReader((root/'ledger.csv').open()))
    assert len(rows)==384
    expected=list((root/'plan').read_text().splitlines())
    groups={}
    for line,r in zip(expected,rows,strict=True):
        key=tuple(int(r[k]) for k in ('seed','n','role','x','critic','clip'))
        assert key==tuple(map(int,line.split())) and key not in groups
        done=r['state'] in ('budget','maintained','lost','stopped')
        maintained=int(r['state']=='maintained')
        groups[key]=dict(low=maintained,high=maintained+int(not done),
                         reached=int(r['reached'])>0,done=done,id=r['id'])
    return groups


def contrasts(groups):
    # (N, E, X, critic, clip) and paired seed, equally weighted over other factors.
    levels=[(2,3,5,9),(1,2,3),(0,1,2,3),(0,1),(0,1)]
    factors=['N','E','X','critic','clip']
    order=[[(9,3),(5,3),(9,5),(9,2)],[(2,1),(3,1),(3,2)],
           [(1,0),(2,0),(3,0),(2,1),(3,1),(3,2)],[(1,0)],[(1,0)]]
    tests=[{k:p} for k,values in enumerate(order) for p in values]
    tests+=[{3:(1,0),4:(1,0)}]+[{0:(9,3),2:(x,0)} for x in (1,2,3)]
    for test in tests:
        label='*'.join(f'{factors[k]}{a}-{b}' for k,(a,b) in test.items())
        for seed in (1801,1802):
            pos=[]
            neg=[]
            for cell in product(*levels):
                if all(cell[k] in p for k,p in test.items()):
                    sign=sum(cell[k]==p[1] for k,p in test.items())%2
                    (neg if sign else pos).append(groups[(seed,*cell)])
            divisor=len(pos)//(2**(len(test)-1))
            low=(sum(r['low'] for r in pos)-sum(r['high'] for r in neg))/divisor
            high=(sum(r['high'] for r in pos)-sum(r['low'] for r in neg))/divisor
            yield label,seed,low,high


def select(groups):
    if not all(r['done'] for r in groups.values()):
        return None
    def rate(**fixed):
        return mean(v['low'] for k,v in groups.items()
                    if all(k[int(i)]==a for i,a in fixed.items()))
    critic,clip=max(product((0,1),repeat=2),key=lambda p:rate(**{'4':p[0],'5':p[1]}))
    role=max((1,2,3),key=lambda e:rate(**{'2':e}))
    chosen={(3,1,0,a,b) for a,b in product((0,1),repeat=2)}
    chosen.update((n,role,x,critic,clip) for n in (2,3,5,9) for x in range(4))
    assert len(chosen) in (19,20)
    return sorted(chosen)


if __name__=='__main__':
    root=Path('raw')
    groups=outcomes(root)
    with (root/'contrasts.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('test','seed','lower','upper'))
        writer.writerows(contrasts(groups))
    choice=select(groups)
    if choice:
        for seed in range(1811,1827):
            for cell in choice:
                print(seed,*cell)
