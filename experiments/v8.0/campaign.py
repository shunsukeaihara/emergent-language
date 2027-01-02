"""Compute paired plateau eligibility from the two stored learning curves."""
from review import Path, stagnant, status
root=Path('raw')
plan=[tuple(map(int,line.split())) for line in (root/'plan').read_text().splitlines()]
for idx,(seed,*levels) in enumerate(plan,1):
    if seed!=1801:
        continue
    other=1+plan.index((1802,*levels))
    bases=[root/str(i) for i in (idx,other)]
    states=[status(b) for b in bases]
    for base,(s,t,_) in zip(bases,states):
        if s!='train' or t%20000 or not t or not stagnant(base,t):
            continue
        if not (base/f'{t}.review').exists() or (base/f'{t}.continue').exists():
            continue
        pair=bases[1-bases.index(base)]
        if (pair/f'{t}.txt').exists():
            result='inspect both' if stagnant(pair,t) else 'other seed progressing'
        else:
            result='other seed not at checkpoint'
        print(base,t,pair,result)
