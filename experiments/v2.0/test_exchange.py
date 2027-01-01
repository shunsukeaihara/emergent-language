"""Check that the intervention leaves training and the normal evaluation intact."""
from subprocess import check_output, run
from dialogue_analysis import normalized
from factorial import SETTINGS, METHODS
from summarize_curves import LIMITS, EXPERIENCE_FLAGS


def check_probe():
    for model, (n, d, s) in zip(METHODS, SETTINGS.values(), strict=True):
        args = ['build/experiment', *model.split('_'), '1', str(n), str(d), str(s),
                '7', *LIMITS, *EXPERIENCE_FLAGS]
        def sample(flags):
            return check_output(args + flags + ['--curve', '1'], text=True).splitlines()

        baseline = sample(['--trace-final'])
        records = sample(['--exchange-final', '3'])
        first = {}
        for line in baseline:
            if line.startswith('trace '):
                _, k, x, g, i, j, mode, msg, *_ = line.split()
                if x != g and mode == '0':
                    first[k, x, g, i] = msg.split(':')[0] if ':' in msg else (
                        '.' if msg == '.' else '!')
        words = {}
        for line in records:
            if line.startswith('response '):
                _, idx, x, j, msg, *values = line.split()
                assert abs(sum(map(float, values[:5])) - 1) < 1e-10
                assert sum(map(int, values[5:])) == 3
                assert (idx, j) not in words
                words[idx, j] = x, msg
        for line in records:
            if line.startswith('input '):
                _, k, x, g, i, idx = line.split()
                m = first.pop((k, x, g, i))
                for j in range(n):
                    if idx in ('0', '-1'):
                        assert m == ('.' if idx == '0' else '!')
                    else:
                        assert words[idx, str(j)] == (x, m)
        assert not first
        actual = [line for line in records[1:] if not line.startswith(('input ', 'response ', 'weights '))]
        assert list(normalized(actual)) == list(normalized(baseline[1:]))
    for flags in [['0'], ['1', '--exchange-final', '2']]:
        assert run(args + ['--exchange-final', *flags, '--curve', '1'], capture_output=True).returncode


if __name__ == '__main__':
    check_probe()
    print('First messages, all listeners, checkpoints and option checks OK')
