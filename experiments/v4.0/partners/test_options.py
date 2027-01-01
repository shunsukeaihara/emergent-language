"""Small CLI checks only on the inspection seed."""
from pathlib import Path
import subprocess

EXE = Path(__file__).resolve().parent.parent.parent/'v2.0/build/experiment'
BASE = '--max-message 16 --max-time 64 --counts --balanced-partners --streams trial --reinstruct 1'.split()
DIAG = ['--peer-probe','--replay-all','--replay-same']


def sample(n, flags, valid=True):
    args = ['rnn','independent','none','1',str(n),'1','0','799',*flags,'--curve','1']
    r = subprocess.run([EXE,*args],text=True,capture_output=True)
    assert r.returncode == (0 if valid else 2), (args,r.stderr)
    if valid:
        rows = r.stdout.splitlines()
        assert rows[0].split() == ['config',*args]
        return [' '.join(r.split()[:-1]) if r.startswith(('point ','end ')) else r
                for r in rows[1:]]


for n in [0,1,4,6,8,10,17]:
    sample(n,BASE,False)
for option in ['--balanced-partners',*DIAG]:
    sample(3,BASE+[option,option],False)
sample(5,[x for x in BASE if x!='--balanced-partners'],False)
sample(5,BASE+['--independent-partners'],False)
sample(5,['legacy' if x=='trial' else x for x in BASE],False)
for n in (2,3,5,9):
    rows = sample(n,BASE+DIAG)
    trials = [v.split() for v in rows if v.startswith('eval ')]
    assert len(trials)==4*n*(n-1)
    assert all(int(r[5])==(640 if int(r[1]) else 1920)//(n-1) for r in trials)
    contacts = [v.split() for v in rows if v.startswith('contact ')]
    assert len(contacts)==n*(n-1)
    assert all(int(v[3])==16//(n-1) and v[1]!=v[2] for v in contacts)
    assert len([v for v in rows if v.startswith(('peers ','replay '))])==3
    if n==5:
        for flag,tag in zip(DIAG,['peers ','replay 0 ','replay 1 ']):
            assert sample(n,BASE+[flag]) == [v for v in rows
                if not v.startswith(('peers ','replay ')) or v.startswith(tag)]
        extra = sample(n,BASE+['--eval-initial'])
        first_update = next(i for i,r in enumerate(extra) if r.startswith('point 1 '))
        assert extra[first_update:] == [v for v in rows if not v.startswith(('peers ','replay '))]
print('Population sizes, contact and evaluation denominators, independent diagnostics OK')
