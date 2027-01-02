"""Read only completed segments, validating the design against the run ledger."""
from pathlib import Path
import sys
import math


def read(base, label):
    seed, n, role, x, critic, clip = map(int, (base.parent/'plan').read_text().splitlines()[int(base.name)-1].split())
    lines = (base/f'{label}.txt').read_text().splitlines()
    name = str(label).split('-')
    step = int(name[-1])
    bank = step//5000
    if name[0] == 'confirm':
        bank += 100
    if name[0] == 'analyze':
        bank += 200
    if step == 32:
        seed, bank = 1798, 1
    assert lines[0] == (f'stability-v1 --cap 100 --clip {clip} --critic {critic} --explore {x} '
                        f'--high 2 --low 1 --people {n} --period 20000 --rate 0.016666666666666666 '
                        f'--role {role} --seed {seed} --smoothing 0.01 {step} {bank}')
    assert lines[-1].startswith('done ') and (base/f'{label}.trace.zst').is_file()
    if len(name)==1:
        assert (base/f'{label}.first.zst').is_file()
        with (base/f'{label}.bin').open('rb') as f:
            assert f.readline().decode().strip()==lines[0].rsplit(' ',1)[0]
            assert len(f.read())==n*(284+19)*8
    ev = {}
    for line in lines[1:]:
        tag,*data=line.split()
        assert all(math.isfinite(float(v)) for v in data)
        if tag=='eval':
            i,j,m,*counts=map(int,data)
            assert len(counts)==8 and sum(counts)==(80 if m else 1200)
            ev[i,j,m]=counts
    assert set(ev)=={(i,j,m) for i in range(n) for j in range(n) if i!=j for m in range(2)}
    return lines,ev


def scores(base,label):
    return [v[1] for (i,j,m),v in sorted(read(base,label)[1].items()) if not m]


def passed(row):
    return sum(row)>=1188*len(row) and min(row)>=1176


def candidate(rows):
    last=rows[-3:]
    return (len(last)==3 and min(map(sum,last))>=1188*len(last[0])
            and max(map(sum,last))-min(map(sum,last))<=12*len(last[0])
            and min(map(sum,zip(*last)))>=3528)


def status(base):
    rows=[]
    reached=0
    for t in range(5000,145000,5000):
        if not (base/f'{t}.txt').exists():
            return 'train',t-5000,t//5000
        rows.append(scores(base,t))
        if reached:
            if t==reached+20000:
                return ('maintained' if all(map(passed,rows[-4:])) else 'lost'),t,0
            continue
        if candidate(rows):
            if not (base/f'confirm-{t}.txt').exists():
                return 'confirm',t,100+t//5000
            if passed(scores(base,f'confirm-{t}')):
                if not (base/f'analyze-{t}.txt').exists():
                    return 'analyze',t,200+t//5000
                read(base,f'analyze-{t}')
                reached=t
                continue
        if t%20000==0 and not (base/f'{t}.review').exists():
            return 'inspect',t,0
        if t==120000:
            return 'budget',t,0


if __name__=='__main__':
    print(*status(Path(sys.argv[1])/sys.argv[2]))
