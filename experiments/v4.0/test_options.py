"""Exercise experiment 4 switches on the inspection seed only."""
from pathlib import Path
from subprocess import run

root = Path(__file__).resolve().parent
exe = root / '../v2.0/build/experiment'


def sample(*flags, limit=2, valid=True):
    args = ['rnn', 'map', 'none', '1', '2', '1', '0', '399',
            '--max-message', str(limit), '--max-time', '64', '--counts',
            '--independent-partners', *flags, '--curve', '1']
    r = run([exe, *args], text=True, capture_output=True)
    assert r.returncode == (0 if valid else 2), (args, r.stderr)
    if valid:
        rows = [line.split() for line in r.stdout.splitlines()]
        assert rows[0] == ['config', *args]
        return [row[:-1] if row[0] in ('point', 'end') else row for row in rows[1:]]


for flags in (['--streams', 'bad'], ['--reinstruct', '2'], ['--swap-same']*2,
              ['--reinstruct', '0']*2, ['--streams', 'trial']*2, ['--swap-all']*2):
    sample(*flags, valid=False)
legacy = sample('--reinstruct', '1', '--streams', 'legacy', limit=16)
assert legacy == [line.split() for line in (root/'baseline_399.txt').read_text().splitlines()[1:]]
plain = {}
for limit in (2, 16):
    for repeat in ('0', '1'):
        flags = ['--streams', 'trial', '--reinstruct', repeat, '--histogram']
        rows = plain[limit, repeat] = sample(*flags, limit=limit)
        hist = [r for r in rows if r[0] == 'hist']
        assert sum(sum(map(int, r[6:])) for r in hist) == 10240
        assert max(len(r[5].rstrip('!')) for r in hist) == limit
        assert all(r[6] == r[7] for r in rows if r[0] == 'eval') == (repeat == '0')
assert len({tuple(rows[0]) for rows in plain.values()}) == 4
assert plain[16, '1'][0] != legacy[0]
both = sample(*flags, '--swap-all', '--swap-same', limit=16)
assert [r for r in both if r[0] != 'swap'] == plain[16, '1']
for mode, flag in enumerate(('--swap-all', '--swap-same')):
    single = sample(*flags, flag, limit=16)
    assert single == [r for r in both if r[0] != 'swap' or r[1] == str(mode)]
    assert sum(r[0] == 'swap' for r in single) == 2
print('Legacy, trial streams, four training settings and independent probes OK')
