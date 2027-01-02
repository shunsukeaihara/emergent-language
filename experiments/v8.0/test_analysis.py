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
