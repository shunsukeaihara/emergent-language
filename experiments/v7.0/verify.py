"""Check the population, trial and paired-comparison denominators after report.sh."""
import csv
from pathlib import Path

from progress import root, status


def rows(name):
    with Path(name + '.csv').open() as f:
        return list(csv.DictReader(f))


def total(data, field):
    return sum(int(row[field]) for row in data)


def verify():
    endpoints = rows('endpoint')
    curve = rows('curve')
    routes = rows('routes')
    directions = rows('directions')
    classes = rows('partition')
    transitions = rows('transitions')
    paired = rows('paired_actions')
    plan = [line.split() for line in (root/'plan').read_text().splitlines()]
    assert len(plan) == len(endpoints) == 16
    assert len(routes) == 32 and len(directions) == 192
    for i, end in enumerate(endpoints, 1):
        state, step, _ = status(root, i)
        assert (int(end['id']), end['state'], int(end['step'])) == (i, state, step)
        assert not list((root/str(i)).glob('*.tmp'))
        points = [r for r in curve if int(r['id']) == i]
        assert [int(r['step']) for r in points] == list(range(5000, step+1, 5000))
        for matched, denom, field in [('0',7200,'wins'),('1',480,'matched')]:
            data = [r for r in classes if r['id'] == str(i) and r['matched'] == matched]
            assert total(data,'n') == denom
            assert total([r for r in data if r['ok']=='1'],'n') == int(end[field])
        assert sum(int(end[k]) for k in ('wins','message','response','unmatched')) == 7200
        checkpoints = [r for r in routes if int(r['id']) == i]
        assert len(checkpoints) == 2
        assert checkpoints[0]['success'] == points[7]['wins']
        assert checkpoints[0]['soloWins'] == points[7]['selfWins']
        assert checkpoints[1]['success'] == end['wins']
        for r in checkpoints:
            assert [r['model'],r['seed']] == plan[i-1][:2]
            sub = [d for d in directions if all(d[k]==r[k] for k in ('id','step','bank'))]
            assert len(sub) == len({(d['speaker'],d['listener']) for d in sub}) == 6
            for field in ('success','earlyEOS','noWordLimit','noContact','passedOnly',
                          'stoppedThenFailed','successLoop','failureLoop','cost'):
                assert total(sub, field) == int(r[field])
            assert min(int(d['success']) for d in sub) == int(r['worst'])
    assert len(set((r['base'],r['variant']) for r in transitions)) == 14
    for a,b in set((r['base'],r['variant']) for r in transitions):
        group = [r for r in transitions if (r['base'],r['variant']) == (a,b)]
        assert total(group, 'n') == 7200
        for field, i in [('before',a),('after',b)]:
            checkpoint = routes[(int(i)-1)*2]
            assert all(int(checkpoint[k]) == total([r for r in group if r[field]==k], 'n')
                       for k in ('success','earlyEOS','noWordLimit','noContact',
                                 'passedOnly','stoppedThenFailed'))
    assert len(paired) == 24
    for a,b in zip(paired[::2],paired[1::2]):
        assert all(a[k]==b[k] for k in ('base','variant','scope','n'))
        assert a['id']==a['base'] and b['id']==b['variant']
    print('16 populations, 32 banks, 192 directions and 14 paired contrasts verified')


if __name__ == '__main__':
    verify()
