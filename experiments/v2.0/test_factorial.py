"""Exercise all six allocations and difference-in-differences on a test seed."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vocabulary import majority
from factorial import CONTRASTS, METRICS, SETTINGS, compare, extract
from summarize_curves import EXPERIENCE_FLAGS, LIMITS, parse


def test_conditions():
    with TemporaryDirectory() as tmp, patch('summarize_curves.POINTS', (1,)):
        path = Path(tmp)/'test.txt'
        for name, condition in SETTINGS.items():
            n, d, s = condition
            cmd = ['build/experiment', 'rnn', 'independent', 'none', '1', str(n),
                   str(d), str(s), '7', *LIMITS, *EXPERIENCE_FLAGS, '--curve', '1']
            path.write_bytes(subprocess.check_output(cmd))
            v, = parse(path, 'rnn_independent_none', 7, limited=True, condition=condition)
            r = extract(v, name)
            assert r['per_branch'] == 1920*n
            assert r['trials'] == 16*n*(d+s)
            assert bool(r['direct_time']) == bool(s)
            assert all(0 <= r[k] <= 1 for k in METRICS)
            assert all(r[f'choices_{i}'] > 0 for i in range(n))
            # A malformed direction count cannot be hidden by the other pairs.
            lines = path.read_text().splitlines()
            fields = lines[3].split()
            fields[5] = str(int(fields[5])-1)
            lines[3] = ' '.join(fields)
            path.write_text('\n'.join(lines))
            try:
                list(parse(path, 'rnn_independent_none', 7, limited=True, condition=condition))
            except ValueError:
                continue
            raise AssertionError('Invalid direction denominator accepted')


def test_contrasts():
    grid = {}
    for name, (n, d, s) in SETTINGS.items():
        value = .10*n + .01*d + .02*s + .03*n*s
        grid['model', 7, 1, name] = dict.fromkeys(METRICS, value)
    with patch('factorial.METHODS', ['model']), patch('factorial.SEEDS', [7]), \
         patch('factorial.POINTS', [1]):
        pairs = {v['contrast']: v for v in compare(grid)}
        del grid['model', 7, 1, '2S']
        assert not list(compare(grid))
    assert set(pairs) == set(CONTRASTS)
    for k, expected in [('3D-2D', .10), ('3S-2S', .13), ('3B-2B', .10),
                        ('2S-2D', .08), ('3S-3D', .11), ('2S-2B', .07),
                        ('3S-3B', .10), ('(3S-3D)-(2S-2D)', .03),
                        ('(3S-3B)-(2S-2B)', .03)]:
        assert abs(pairs[k]['self_last']-expected) < 1e-12


if __name__ == '__main__':
    assert majority({'a': 80, 'b': 80}) == ''
    assert majority({'ab': 80}) == ''
    assert majority({'b': 79, 'a': 81}) == 'a'
    test_conditions()
    test_contrasts()
    print('Allocations, denominators, paired contrasts and interactions OK')
