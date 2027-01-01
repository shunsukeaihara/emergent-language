"""Check the old prefix, CLI boundaries and all time budgets."""
from pathlib import Path
from subprocess import run, check_output
from readings import args, read_run

exe = '../v2.0/build/experiment'
for side,stop in [(2,10001),(4,40001)]:
    result = run([exe,*args(1199,side,64,[0,stop])],capture_output=True)
    assert result.returncode == 2

for limit in (10,64,128):
    command = args(1199,4,limit,[0,35],replay=False)
    def sample(binary):
        result = run([binary,*command],check=True,text=True,capture_output=True)
        Path('build/long-check.txt').write_text(result.stdout)
        read_run(Path('build/long-check.txt'),1199,4,limit,[0,35],replay=False)
        return [line.rsplit(' ',1)[0] if line.startswith(('point ','end curve ')) else line
                for line in result.stdout.splitlines()]
    assert sample('build/prior')==sample(exe)
print('All time budgets, regressions and round limits OK')
for stage in ('long','tight'):
    if (Path('raw')/stage).exists():
        continue
    Path('build',stage+'-version').write_bytes(check_output(
        ['bash','-c','sha256sum ../v2.0/build/experiment ../v2.0/{Makefile,*.hpp,*.cpp} ../v1.0/{model,rnn}.hpp run.sh']))
