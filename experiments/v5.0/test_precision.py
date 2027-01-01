"""Check segment equivalence, evaluation isolation and stopping logic."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import sys

from precision import outcome

exe = Path(sys.argv[1] if len(sys.argv)>1 else '../v2.0/build/experiment').resolve()
base = ('rnn independent none 1 3 1 0 1199 --side 4 --max-message 16 --max-time 64 '
        '--counts --balanced-partners --streams trial --reinstruct 1')


def sample(flags,valid=True):
    result = run([exe,*(base+' '+flags).split()],text=True,capture_output=True,cwd=tmp)
    assert result.returncode==(0 if valid else 2),result.stderr
    return [l for l in result.stdout.splitlines() if l.startswith('eval ')]


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    full = sample('--grid-save full --curve 6')
    sample('--grid-save first --eval-bank 1 --curve 2')
    assert sample('--grid-resume first --grid-save resumed --curve 6')==full
    assert (root/'full').read_bytes()==(root/'resumed').read_bytes()
    assert sample('--grid-resume resumed --eval-bank 2 --curve 6')!=full
    sample('--grid-resume resumed --curve 5',False)
    sample('--grid-save full --curve 7',False)
    sample('--eval-bank 2048 --curve 1',False)
    independent = base
    base = base.replace('independent', 'map')
    sample('--grid-resume full --curve 6',False)
    mapped = sample('--grid-save map-full --curve 6')
    sample('--grid-save part --eval-bank 1 --curve 2')
    assert sample('--grid-resume part --grid-save map-resumed --curve 6')==mapped
    assert (root/'map-full').read_bytes()==(root/'map-resumed').read_bytes()
    assert mapped!=full
    assert sample('--grid-resume map-full --eval-bank 2 --curve 6')!=mapped
    base = independent
    sample('--grid-resume map-full --curve 6',False)
    (root/'bad').write_text('grid1 1199 128\n6\n')
    sample('--grid-resume bad --curve 6',False)
    for step in (9999,39999):
        fields=(root/'first').read_text().splitlines()
        fields[1]=str(step)
        (root/'edge').write_text('\n'.join(fields))
        sample(f'--grid-resume edge --grid-save x{step} --curve {step+2}')
        sample(f'--grid-resume edge --grid-save y{step} --curve {step+1}')
        sample(f'--grid-resume y{step} --grid-save z{step} --curve {step+2}')
        assert (root/f'x{step}').read_bytes()==(root/f'z{step}').read_bytes()


def row(x):
    return dict(success=x,first=x,worst=x,**dict.fromkeys(['01','02','10','12','20','21'],x))


assert outcome([row(90),row(91),row(92)])=='reached'
assert outcome([row(90),row(90),dict(row(90),**{'20':89})])=='continue'
assert outcome([row(80)]*7)=='continue'
assert outcome([row(80)]*8)=='plateau'
assert outcome([row(40),row(55)]*4)=='unstable'
assert outcome([row(x) for x in range(20,100,10)])=='continue'
print('Resume, bank isolation, boundaries, stability and plateau checks OK')
