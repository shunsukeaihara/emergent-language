from status import *
from collections import Counter
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v6.0'))
from audit import replay


def stream(path):
    with subprocess.Popen(['zstd','-dc',path],stdout=subprocess.PIPE,text=True) as p:
        yield from p.stdout
        assert p.wait()==0


def trials(base,label):
    lines,ev=read(base,label)
    n=max(i for i,j,m in ev)+1
    rows=stream(base/f'{label}.trace.zst')
    assert next(rows).strip()==lines[0]
    seen=set()
    for line in rows:
        key,turns,t,r,s=replay(line,n)
        assert key not in seen
        seen.add(key)
        i,j,x,g,k=key
        ev[i,j,x==g][2*r+s]-=1
        yield key,(turns,t,r,s)
    assert len(seen)==1280*n*(n-1) and not any(any(v) for v in ev.values())


if __name__=='__main__':
    assert passed([1176,1200]) and not passed([1175,1200])
    assert candidate([[1176,1200]]*3) and not candidate([[1175,1200]]*3)
    assert replay('0 1 0 1 0 02:34,1;1,2 2 | 2 0 1 0.9801',3)[-1]==1
    assert replay('0 1 0 1 0 02:14,4;4,2 2 | 2 0 0 -1',3)[-1]==0
    root=Path('build/smoke')
    configs=set()
    for f in root.glob('*/32.txt'):
        lines,ev=read(f.parent,32)
        configs.add(lines[0])
        count=Counter()
        for line in stream(f.parent/'32.first.zst'):
            i,j,x,g,m,y,c=line.split()
            count[i,j]+=int(c)
        n=1+max(i for i,j,m in ev)
        assert len(count)==len(ev)//2 and set(count.values())=={512//(n-1)}
    assert len(configs)==192
    for i in [1,4,12,20]:
        assert sum(1 for _ in trials(root/str(i),32))==7680
