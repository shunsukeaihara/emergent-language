"""Boundary, corruption and missing-pair tests using the inspection seed."""
from pathlib import Path
from tempfile import TemporaryDirectory

from readings import ROOT, read_run
from summary import decide


def boundary(n):
    return [dict(seed=seed,side=side,limit=10,success=90,A=.05,length_min=5 if side==4 else 0)
            for seed in range(1200,1200+n) for side in (2,4)]


rows = boundary(6)
assert decide('explore',rows)
assert not decide('explore',rows[:-1])
assert not decide('explore',rows[1:])
for field in ('success','A','length_min'):
    sample = boundary(6)
    sample[-1][field] -= .001
    assert not decide('explore',sample)
sample = boundary(7)
sample[-1]['length_min'] = 0
assert not decide('explore',sample)
verify = boundary(12)
for row in verify:
    row['seed'] -= 100
assert decide('verify',verify) and not decide('verify',verify[1:])

original = (ROOT/'raw/pilot/1199_4_10.txt').read_text()
with TemporaryDirectory() as temp:
    path = Path(temp)/'run.txt'
    for broken in [original.replace('--side 4','--side 2'),original.split('end curve')[0],
                   original.replace('word ','unknown ',1),original.replace('direction ','unknown ',1),
                   original.replace('eval 0 0 0 1 1200','eval 0 0 0 1 1199',1)]:
        path.write_text(broken)
        try:
            read_run(path,1199,4,10)
        except ValueError:
            continue
        raise AssertionError('Invalid run accepted')
print('Thresholds, missing pairs, incorrect settings and incomplete output OK')

from long_summary import classify

for values,expected in [((90,91,92),'high'),((88,89,90),'stable'),((88,94,93),'rising'),
                        ((95,94,90),'falling'),((90,94,91),'unclear')]:
    curve = dict(zip((10000,30000,35000,40000),(0,*values)))
    assert classify(curve)['result']==expected
print('Long-run stability and progress boundaries OK')
