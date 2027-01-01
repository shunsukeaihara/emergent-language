"""Small runs on the inspection seed. Check diagnostic isolation and log validation."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from readings import ROOT, arguments, read_run

EXE = ROOT.parent.parent/'v2.0/build/experiment'
points = (0, 1, 2)
full = arguments(599, 1, points, 4)
base = full[:full.index('--require-start-rounds')]
tail = full[full.index('--curve'):]


def sample(args, ok=True):
    r = run([EXE, *args], capture_output=True, text=True)
    assert r.returncode == (0 if ok else 2), (args,r.stderr)
    return r.stdout.splitlines()


def normalized(rows):
    return [' '.join(v.split()[:-1]) if v.startswith(('point ','end ')) else v
            for v in rows[1:]]


for bad in [['--require-start-rounds','-1'], ['--require-start-rounds','3'],
            ['--probe-draws-per-half','0'], ['--probe-draws-per-half','-1'],
            ['--eval-initial']*2, ['--task-counts']*2, ['--message-probabilities']*2,
            ['--require-start-rounds','0']*2, ['--eval-required-start']*2]:
    sample(base+bad+tail, False)
for option, value in [('--max-message','16'),('--reinstruct','1'),('--streams','legacy')]:
    bad = full.copy()
    bad[bad.index(option)+1] = value
    sample(bad, False)
sample(['rnn','independent',*full[2:]], False)
assert normalized(sample(base+tail)) == normalized(sample(base+['--require-start-rounds','0']+tail))
# The old weight export serves as a bitwise check after intermediate evaluations.
def final(flags):
    args = base+['--require-start-rounds','1','--exchange-final','1']+flags+tail
    rows = normalized(sample(args))
    return [v for v in rows[rows.index(next(v for v in rows if v.startswith('point 1 ')))+1:]
            if v.startswith(('weights ','point ','eval ','experience '))]


control = final([])
for opt in [['--eval-initial'],['--task-counts'],['--probe-draws-per-half','4'],
            ['--message-probabilities'],['--eval-required-start'],['--swap-all','--swap-same']]:
    assert final(opt) == control, opt
with TemporaryDirectory() as tmp:
    path = Path(tmp)/'trial'
    lines = sample(full)
    path.write_text('\n'.join(lines))
    train, runs, metrics, tr, cpu = read_run(path,599,1,points,4)
    assert train[1]['silent'] == 0 and train[2]['silent'] > 0
    assert len(tr) == 8 and len(runs) == 24 and len(metrics) == 3
    for tag in ['end','eval','task','hist','mass','probe','required_hist','swap','point']:
        changed = lines.copy()
        changed.pop(next(i for i,v in enumerate(lines) if v.startswith(tag+' ')))
        path.write_text('\n'.join(changed))
        try:
            read_run(path,599,1,points,4)
        except ValueError:
            continue
        raise AssertionError(tag)
    path.write_text('\n'.join(lines))
    try:
        read_run(path,599,0,points,4)
    except ValueError:
        pass
    else:
        raise AssertionError('mixed conditions')
print('Arguments, training isolation, denominators, incomplete and mixed runs OK')
