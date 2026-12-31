"""Regression checks for extended training using a non-exploration seed."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from summarize_curves import METHODS, POINTS, parse


def run(model, *options, valid=True):
    args = ['build/experiment', *model.split('_'), '1', '2', '1', '0', '7', *options]
    result = subprocess.run(args, text=True, capture_output=True)
    assert result.returncode == (0 if valid else 2), (args, result.stderr)
    return result.stdout.splitlines()


def test():
    for invalid in [[], ['0'], ['-5'], ['5', '5'], ['2', '1'], ['1a'], ['10001']]:
        run(METHODS[0], '--curve', *invalid, valid=False)
    short = run(METHODS[0])
    one = run(METHODS[0], '--curve', '35')
    two = run(METHODS[0], '--curve', '1', '35')
    assert one[-10].split()[:8] == ['point', '35', *next(
        line.split()[2:4] + line.split()[5:] for line in short if line.startswith('round 35 '))]
    assert one[-10].split()[:8] == two[-10].split()[:8]
    assert one[-9:-1] == two[-9:-1]
    # Expand one evaluation into a synthetic log to exercise the record checks.
    with TemporaryDirectory() as directory:
        path = Path(directory)/'test.txt'
        config = one[0].split()[:-1] + list(map(str, POINTS))
        lines = [' '.join(config)]
        for index, t in enumerate(POINTS, 1):
            lines.extend([f'point {t} {32*t} {index} 0 0 0 0 0 1 1 0 0 0 0 1', *one[-9:-1]])
        lines.append(one[-1])
        path.write_text('\n'.join(lines))
        assert len(list(parse(path, METHODS[0], 7))) == len(POINTS)
        for broken in [lines[:-1], [*lines[:2], lines[2].replace('1920', '1919'), *lines[3:]]]:
            path.write_text('\n'.join(broken))
            try:
                list(parse(path, METHODS[0], 7))
            except (ValueError, RuntimeError):
                continue
            raise AssertionError('incomplete evaluation accepted')
    print('Checkpoint isolation, short-run equivalence, argument and record checks OK')


if __name__ == '__main__':
    test()
