"""Paired 40k checkpoints. Read only verified logs, never choose a checkpoint by accuracy."""
from collections import Counter, defaultdict
from pathlib import Path
import csv

from progress import root, read, load
from diagnose import dump, pathrow

# The five failure states are mutually exclusive. A later stop takes priority
# over an earlier pass through the goal.
FAILURES = ('earlyEOS', 'noWordLimit', 'noContact', 'passedOnly', 'stoppedThenFailed')


def outcome(row):
    if row['ok']:
        return 'success'
    if not row['words']:
        return 'earlyEOS' if row['end'] == 0 else 'noWordLimit'
    if row['hit']:
        return 'stoppedThenFailed'
    if row['passed']:
        return 'passedOnly'
    return 'noContact'


def checkpoint(i, label, step, bank, directions=None):
    name, seed, *_ = (root/'plan').read_text().splitlines()[i-1].split()
    wins, data = read(root, i, label, step, bank, True)
    solo = load(root/str(i), label)
    counts = Counter()
    cases = {}
    pairs = defaultdict(Counter)
    words = defaultdict(Counter)
    usage = defaultdict(Counter)
    for key, value in data.items():
        speaker, listener, start, goal, repeat = key
        turns, cost, reason, ok = value
        if start == goal:
            pairs[speaker,listener]['matchedEOS'] += cost == 0 and ok
            continue
        row = pathrow(key, value)
        result = outcome(row)
        pair = pairs[speaker,listener]
        pair[result] += 1
        if row['hit']:
            first_hit = next(t for t, u in enumerate(turns) if u[4] == goal)
            pair['endedOnFirstHit'] += first_hit == len(turns)-2 and ok
        pair['cost'] += cost
        delivered = [t[1] for t in turns if t[1]]
        words[speaker].update(delivered)
        usage[speaker].update(set(delivered))
        if row['cycle']:
            pair['successLoop' if ok else 'failureLoop'] += 1
            pair['sameWordExit'] += ok and row['escape'] == 'response'
        first = turns[0]
        if first[1]:
            pair['delivered'] += 1
            pair['direct'] += first[4] == goal
            p, stops, _, _ = solo[speaker,start,goal]
            action = int(first[2][0]) if first[2] else 4
            pair['initialAgreement'] += p[action]
            if first[4] is not None:
                pair['endpointAgreement'] += stops[first[4]] / 10
        cases[key] = result
        counts[result] += 1
        if ok:
            if row['words'] == 1:
                counts['oneWordWin'] += 1
            elif row['cycle']:
                counts['repeatedWin'] += 1
            else:
                counts['multiNoCycle'] += 1
        if row['hit']:
            counts['everStopped'] += 1
        if row['cycle']:
            counts['successLoop' if ok else 'failureLoop'] += 1
        if not ok:
            counts[f'end{reason}'] += 1
            if row['words'] and all(t[4] is None for t in turns):
                counts['noCompletedReply'] += 1
            for x, m, a, path, y in turns:
                if y is not None:
                    counts['replies'] += 1
                    counts['immediateStop'] += not a
                    counts['returnAfterMoves'] += bool(a) and x == y
        if turns[0][4] == goal:
            counts['firstAtGoal'] += 1
        counts['cost'] += cost
    assert len(cases) == 7200 and counts['success'] == sum(wins)
    assert sum(counts[k] for k in FAILURES) == 7200-sum(wins)
    assert counts['oneWordWin'] + counts['repeatedWin'] + counts['multiNoCycle'] == sum(wins)
    assert counts['repeatedWin'] == counts['successLoop']
    assert counts['everStopped'] == counts['success'] + counts['stoppedThenFailed']
    for (_,x,g), (_,s,_,p) in solo.items():
        if x == g:
            continue
        counts['soloWins'] += s[g]
        counts['soloCut'] += s[None]
        if p:
            counts['predicted'] += s[p.index(max(p))]
    if directions is not None:
        for (speaker, listener), c in sorted(pairs.items()):
            assert sum(c[k] for k in FAILURES) + c['success'] == 1200
            d = dict(id=i, model=name, seed=seed, step=step, bank=bank,
                     speaker=speaker, listener=listener)
            for k in ('success', *FAILURES, 'matchedEOS', 'endedOnFirstHit', 'successLoop', 'sameWordExit',
                      'failureLoop', 'cost', 'delivered', 'direct'):
                d[k] = c[k]
            for k in ('initialAgreement', 'endpointAgreement'):
                d[k] = c[k]/c['delivered'] if c['delivered'] else None
            assert c['delivered'] + c['earlyEOS'] + c['noWordLimit'] == 1200
            assert c['endedOnFirstHit'] <= c['success'] <= 1200
            assert c['sameWordExit'] <= c['successLoop'] <= c['success']
            directions.append(d)
    fields = ('success', *FAILURES, 'everStopped', 'firstAtGoal', 'successLoop',
              'failureLoop', 'noCompletedReply', 'replies', 'immediateStop',
              'returnAfterMoves', 'end0', 'end1', 'end2', 'end3',
              'cost', 'soloWins', 'soloCut', 'predicted', 'oneWordWin', 'multiNoCycle')
    if directions is not None:
        for speaker in range(3):
            freq = words[speaker]
            m = min(freq, key=lambda w: (-freq[w], w), default='')
            counts[f'word{speaker}'] = m
            counts[f'uses{speaker}'] = freq[m]
            counts[f'sends{speaker}'] = sum(freq.values())
            counts[f'dialogs{speaker}'] = usage[speaker][m]
            fields += tuple(f'{key}{speaker}' for key in ('word','uses','sends','dialogs'))
    return dict(id=i, model=name, seed=seed, step=step, bank=bank,
                worst=min(wins), **{k: counts[k] for k in fields}), cases


def main():
    rows, cases, directions = [], {}, []
    with open('endpoint.csv') as f:
        endpoints = {int(r['id']):r for r in csv.DictReader(f)}
    assert set(endpoints) == set(range(1,17))
    for i, e in endpoints.items():
        row, cases[i] = checkpoint(i, 40000, 40000, 8, directions)
        rows.append(row)
        step = int(e['step'])
        bank = {'analyze':2047, 'confirm':2046}.get(e['endpoint'], step//5000 + 2*(step//5000>=2046))
        final, _ = checkpoint(i, e['endpoint'], step, bank, directions)
        assert final['success'] == int(e['wins'])
        assert final['soloWins'] == int(e['selfWins'])
        assert final['failureLoop'] == int(e['repeat'])
        assert final['stoppedThenFailed'] == int(e['hit'])
        assert final['replies'] == int(e['completedResponses'])
        assert final['immediateStop'] + final['returnAfterMoves'] == int(e['noMove'])
        rows.append(final)
    dump(Path('routes.csv'), rows)
    dump(Path('directions.csv'), directions)

    # Post-hoc follow-up of the sharp 85k -> 90k drop in run 12.
    collapse = []
    for n in (85000,90000):
        checkpoint(12,n,n,n//5000,collapse)
    dump(Path('collapse.csv'),collapse)

    transitions = []
    for old, new in [(1,3),(3,5),(5,7),(5,9),(5,11),(5,13),(7,15)]:
        for k in (0,1):
            a,b = old+k,new+k
            assert cases[a].keys() == cases[b].keys()
            counts = Counter((cases[a][key], cases[b][key]) for key in cases[a])
            assert sum(counts.values()) == 7200
            for (before,after), n in sorted(counts.items()):
                transitions.append(dict(base=a, variant=b, before=before, after=after, n=n))
    dump(Path('transitions.csv'), transitions)


if __name__ == '__main__':
    main()
