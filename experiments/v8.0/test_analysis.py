from analyze import vocabulary, Counter, agree
from status import candidate, passed
from spread import compare
from io import StringIO
from collections import defaultdict

assert not candidate([[1200,1200]]*2)
assert candidate([[1176,1200]]*3)
assert not candidate([[1175,1200]]*3)
assert not passed([1175,1200,1200])
assert agree(Counter([None]*5),Counter([None]*5))==0
sample={}
for i in range(2):
    for x in range(16):
        for g in range(16):
            for k in range(5):
                sample[i,1-i,x,g,k]=([(x,'b','',(),g)],1,0,1)
v=vocabulary(sample)
assert v['C'][0]==v['P'][0]==v['swap'][0]==v['J'][0]==1
assert v['D'][0]==0 and 'other' not in v
for key in sample:
    i,j,x,g,k=key
    sample[key]=([(x,'b','',(),x)],1,0,0)
v=vocabulary(sample)
assert v['J'][0]==0 and v['L_wrong'][0]==1
for key in sample:
    sample[key]=([(key[2],None,None,(),None)],0,0,0)
v=vocabulary(sample)
assert v['J'][0]==0 and 'L' not in v

a,b=(0,1,'a'),(0,1,'b')
total=Counter({(0,1,0):5,(0,1,1):5})
users={a:Counter([0,1]),b:Counter([0,1])}
success={a:Counter([0,1]),b:Counter([1])}
result=compare((2,total,users,users,success),(2,total,{a:Counter([0,0,1])},{},{}),StringIO())
assert result['pairs']==result['wins']==result['lost_low']==1

from confirm import sign_flip, primary
from comparisons import select, contrasts
from itertools import product

assert sign_flip([0]*16)==1 and sign_flip([1]*16)==2/65536
d={(s,3,1,0,a,b):a for s in range(1811,1827) for a in (0,1) for b in (0,1)}
assert [r['supported'] for r in primary(d)]==[True,False,False]
g={k:dict(done=True,low=k[-2]*k[-1],high=k[-2]*k[-1]) for k in product(
    (1801,1802),(2,3,5,9),(1,2,3),range(4),(0,1),(0,1))}
assert len(select(g))==19
assert all(lo==hi==(1 if '*' in label and 'critic' in label else .5 if label.startswith(('critic','clip')) else 0) for label,s,lo,hi in contrasts(g))
next(iter(g.values()))['done']=False
assert select(g) is None
