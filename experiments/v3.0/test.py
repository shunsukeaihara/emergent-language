"""Small frozen checks on the two specified seed-100 populations."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from records import cohort, source, require


def evaluate(path, site, same='0', ok=True):
    cmd = ['build/evaluate','--weights',str(path),'--site',site,
           '--same-length',same,'--eval-seed','100']
    r = run(cmd, text=True, capture_output=True)
    require((r.returncode == 0) == ok, (cmd, r.stderr))
    return r.stdout.splitlines()[1:-1]


runs = cohort()
for key in [('2D','rnn_map_none',100),('3S','flow_inverse_multi',100)]:
    path = source(key)
    run(['build/test',str(path)],check=True)
    normal = evaluate(path,'normal')
    require(normal and normal == evaluate(path,'sham'), key)
    for own,branch in enumerate(['other','self']):
        rows = [r.split() for r in normal if r.startswith(f'result 0 {own} ')]
        for col,name in [(6,'first'), (7,'last')]:
            n = int(runs[key]['per_branch'])
            require(sum(int(r[col]) for r in rows)/n == float(runs[key][branch+'_'+name]),key)
    print(key,'normal and sham identical')

evaluate(path,'unknown',ok=False)
evaluate(path,'normal','1',ok=False)
with TemporaryDirectory() as folder:
    bad = Path(folder)/'bad.txt'
    original = path.read_text()
    for text in [original.split('end curve')[0],original.replace('weights 0 ','weights 0 nan '),
                 original.replace('point 10000 ','point 9999 '),
                 original.replace('input 0 0 1 0 ','input 0 0 1 1 ')]:
        bad.write_text(text)
        evaluate(bad,'normal',ok=False)
print('Invalid modes and malformed files rejected')
