"""Regression checks for extended training using a non-exploration seed."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from dialogue_analysis import decode, normalized
from summarize_curves import LIMITS, METHODS, POINTS, parse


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
    for invalid in [['--max-message', '-1'], ['--max-time', '0', '--max-time', '1'],
                    ['--max-time'], ['--unknown', '1']]:
        run(METHODS[0], *invalid, '--curve', '1', valid=False)
    disabled = run(METHODS[0], '--max-time', '0', '--max-message', '0', '--curve', '35')
    assert disabled[1].split()[:-1] == one[1].split()[:-1] and disabled[2:-1] == one[2:-1]
    for flag, col in [('--max-message', 1), ('--max-time', 2)]:
        limited = run(METHODS[0], flag, '1', '--curve', '1')
        cuts = limited[2].split()
        assert cuts[0] == 'cuts' and int(cuts[col]) > 0 and int(cuts[3-col]) == 0
    traced = run(METHODS[0], *LIMITS, '--trace-final', '--curve', '1')
    plain = run(METHODS[0], *LIMITS, '--curve', '1')
    assert list(normalized(traced)) == list(normalized(plain))
    assert sum(line.startswith('trace ') for line in traced) == 3*5120
    # Target 10 is reached and lost inside an action sequence.
    missed = decode(0, 2, ['a:10'] + ['a:']*61 + ['!b'])
    assert missed['cut_no_goal'] and not missed['cut_never_touched']
    assert missed['time'] == 64 and missed['dialogue_cuts'] == 1
    # The last action is refused; applying it would change the diagnosis.
    refused = decode(0, 2, ['b:'+'0'*63+'1'])
    assert refused['cut_never_touched'] and refused['cut_single']
    assert decode(0, 2, ['a:1', '.'])['last'] == 1
    assert decode(0, 2, ['a'*16+'!b'])['message_cuts'] == 1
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
        # Include both types of failures and reject an impossible success count.
        limited = [' '.join([*config[:9], *LIMITS, *config[9:]])]
        for line in lines[1:]:
            if line.startswith('point '):
                limited.extend([line, 'cuts 0 0'])
            elif line.startswith('eval '):
                limited.append(line+' 1 1')
            else:
                limited.append(line)
        path.write_text('\n'.join(limited))
        assert len(list(parse(path, METHODS[0], 7, limited=True))) == len(POINTS)
        limited[3] = limited[3].rsplit(' ', 2)[0]+' 1920 0'
        path.write_text('\n'.join(limited))
        try:
            list(parse(path, METHODS[0], 7, limited=True))
        except ValueError:
            pass
        else:
            raise AssertionError('failures included in successes')
    print('Checkpoint isolation, short-run equivalence, argument and record checks OK')


if __name__ == '__main__':
    test()
