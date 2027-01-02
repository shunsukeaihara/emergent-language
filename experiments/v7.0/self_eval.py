"""Reconstruct every solo rollout, retaining missing STOP."""
from collections import Counter
from math import isclose
from itertools import product


def endpoint(x,a):
    assert len(a)<=129 and set(a[:-1])<=set("0123")
    for move in a[:-1]:
        u,v=divmod(x,4)
        x=(x-4 if u else x,x+4 if u<3 else x,x-1 if v else x,x+1 if v<3 else x)[int(move)]
    if a[-1]=='4':
        return x
    assert len(a)==129 and a[-1] in "0123"


def load(base,label):
    out={}
    with (base/f"{label}.self").open() as f:
        header=next(f)
        assert header==(base/f"{label}.txt").open().readline()
        for line in f:
            i,x,g,*fields=line.split()
            key=tuple(map(int,(i,x,g)))
            assert key not in out
            p=list(map(float,fields[:5]))
            prediction=list(map(float,fields[5:-10]))
            assert len(prediction)==16*(header.split()[-4]=="1")
            for probs in (p,prediction):
                if probs:
                    assert min(probs)>=0 and isclose(sum(probs),1)
            actions=fields[-10:]
            stops=Counter(endpoint(int(x),a) for a in actions)
            out[key]=p,stops,actions,prediction
    assert set(out)==set(product(range(3),range(16),range(16)))
    return out
