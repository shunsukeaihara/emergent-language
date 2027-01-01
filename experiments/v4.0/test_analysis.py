"""Boundary cases for the continuation decision and the saved-record reader."""
import math
from tempfile import TemporaryDirectory
from pathlib import Path

from analyze import ROOT, collect, contrasts, decisions, read_run, wilson


def example(seed, first, delta, gap, changed=300):
    row = dict(rounds=10000, seed=seed, n=3840, limit=2, matched=0, own=0,
               repeat=0, first=first, same_first=first-delta, same_changed=changed,
               all_first=0, all_changed=0)
    return [row, row | dict(repeat=1, first=first-gap)]


def test_thresholds():
    rows = (example(1, 3456, 192, 192) + example(2, 3455, 192, 191)
            + example(3, 2752, 192, 0) + example(4, 2751, 192, -1)
            + example(5, 3456, 191, 0) + example(6, 3456, 0, 0, 0))
    a,b,c,d,e,f,missing = decisions(rows, range(1,8))
    assert a['both'] and a['improved']
    assert not b['both'] and b['symbols'] and not b['improved']
    assert c['above'] and c['symbols'] and not c['task']
    assert not d['above'] and d['drop'] and not d['symbols']
    assert e['task'] and not e['drop']
    assert f['drop'] is f['symbols'] is None and not f['both']
    assert missing['task'] is None and not missing['both']
    pairs = list(contrasts(rows))
    effect = next(v for v in pairs if v['contrast'] == 'no_minus_repeat')
    assert (effect['positive'], effect['zero'], effect['negative']) == (2,3,1)
    assert math.isclose(effect['se']*math.sqrt(6), effect['sd'])
    assert all(v['pairs'] == 5 for v in pairs if v['contrast'] == 'normal_minus_same')
    assert tuple(round(x,3) for x in wilson(27,30)) == (.744,.965)


def test_records():
    completion, training, evaluation, primary = collect('pilot')
    assert len(completion) == 4 and len(training) == 24 and len(evaluation) == 96
    assert sum(v['incomplete'] + sum(v[f'y{k}'] for k in range(4)) for v in primary) == 3840
    source = (ROOT/'raw/pilot/399_0_2.txt').read_text().splitlines()
    with TemporaryDirectory() as tmp:
        file = Path(tmp)/'bad.txt'
        for change in ('incomplete', 'setting', 'message', 'probe', 'denominator'):
            lines = source.copy()
            if change == 'incomplete':
                lines.pop()
            if change == 'setting':
                lines[0] = lines[0].replace('--reinstruct 0', '--reinstruct 1')
            if change == 'message':
                lines.pop(next(i for i, line in enumerate(lines) if line.startswith('hist ')))
            if change == 'probe':
                lines[-2] = lines[-2].rsplit(' ',1)[0]+' 9999'
            if change == 'denominator':
                lines[3] = lines[3].replace('1920','1919',1)
            file.write_text('\n'.join(lines))
            try:
                read_run(file,399,0,2)
            except ValueError:
                continue
            raise AssertionError('invalid record accepted: '+change)


if __name__ == '__main__':
    test_thresholds()
    test_records()
    print('Thresholds, contrasts, missing controls and pilot record checks OK')
