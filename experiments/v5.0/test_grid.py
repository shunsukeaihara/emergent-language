from collections import Counter
from subprocess import run
from vocabulary import alignment

for a,b,reverse,expected in [('a','a',False,0),('a','bb',False,0),
                             ('a','b',False,.5),('a','b',True,-.5)]:
    words = {(i,x,g):Counter({(a,b)[((g-x)%3==1) ^ (reverse and i==2)]:10})
             for i in range(3) for x in range(3) for g in range(3) if x!=g}
    assert min(alignment(words,3))==expected


def sample(flags, valid=True):
    args = ('../v2.0/build/experiment rnn independent none 1 3 1 0 1199 '
            '--max-message 16 --max-time 10 --counts --balanced-partners '
            '--streams trial '+flags+' --curve 1').split()
    r = run(args,text=True,capture_output=True)
    assert r.returncode == (0 if valid else 2), (args,r.stderr)
    return [l for l in r.stdout.splitlines() if l.startswith(('eval ','contact ','word ','direction ','replay '))]


for flags in ['--side 3','--side 4 --side 2','--directions','--side 4 --histogram']:
    sample(flags,False)
base = '--side 4 '
full = sample(base+'--words --directions --replay-same --replay-all')
for flags,tags in [('',()),('--words',('word ',)),
                   ('--replay-all --directions',('direction 0','replay 0')),
                   ('--replay-same --directions',('direction 1','replay 1'))]:
    assert sample(base+flags)==[l for l in full if l.startswith(('eval ','contact ')+tags)]
assert sample('--side 2')==sample('')
print('Grid CLI, independent diagnostics and vocabulary OK')
