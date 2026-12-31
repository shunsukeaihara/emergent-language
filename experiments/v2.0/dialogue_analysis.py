"""Reconstruct actions from --trace-final logs; no training or sampling."""
import csv
import hashlib
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from summarize import FIELDS, require, write
from summarize_curves import METHODS, SEEDS, POINTS, CUT_FIELDS, LIMITS, EXPERIENCE_FLAGS

TRACE = Path('raw/traces')
MODES = ('other', 'self', 'paired_self')
CHECK = FIELDS + CUT_FIELDS
METRICS = ['other_first', 'self_first', 'other_last', 'self_last']


def change(x, a):
    mask = 2 if a in '01' else 1
    return x | mask if a in '13' else x & ~mask


def decode(x, goal, parts):
    """The last symbol after ! or last action without a terminator was refused."""
    stats = Counter(n=1)
    prev = None
    states = [x]
    t = longest = writes = 0
    touched = False
    for pos, part in enumerate(parts):
        if part == '.':
            stats['silent'] = int(not pos)
            if not pos:
                stats['first'] = int(x == goal)
            stats['last'] = int(x == goal)
            stats['fast'] = int(x == goal and t <= 6)
            break
        if '!' in part:
            prefix, refused = part.split('!')
            t += len(prefix)
            require(len(refused) == 1 and (len(prefix) == 16 or t == 64), part)
            stats['message_cuts' if len(prefix) == 16 else 'dialogue_cuts'] = 1
            stats['speech_end'] = 1
            break
        msg, actions = part.split(':')
        require(0 < len(msg) <= 16 and set(msg) <= {'a','b'} and set(actions) <= set('0123'), part)
        # A completed response always has a following token, even a bare EOS.
        partial = pos == len(parts)-1
        if partial:
            require(bool(actions), part)
            actions = actions[:-1]
        t += len(msg) + len(actions)
        longest = max(longest, len(actions))
        writes += len(actions)
        old = x
        for a in actions:
            x = change(x, a)
            touched |= x == goal
        if partial:
            require(t == 64, part)
            stats['dialogue_cuts'] = stats['action_end'] = 1
            break
        states.append(x)
        if not pos:
            stats['first'] = int(x == goal)
            stats[f'end_{x:02b}'] = 1
            stats['first_unchanged'] = int(old == x)
            stats['first_empty'] = int(not actions)
        stats['turns'] += 1
        stats['empty'] += not actions
        stats['unchanged'] += old == x
        stats['repeated'] += msg == prev
        stats['lost'] += old == goal and x != goal
        prev = msg
    require(pos == len(parts)-1 and t <= 64, parts)
    stats['time'] = t
    if stats['dialogue_cuts']:
        stats.update(dict(
            cut_turns=stats['turns'], cut_writes=writes, cut_empty=stats['empty'],
            cut_repeat=stats['repeated'], cut_unchanged=stats['unchanged'],
            cut_no_goal=int(goal not in states[1:]), cut_never_touched=int(not touched),
            cut_pending_goal=int(goal not in states[1:] and x == goal),
            cut_no_writes=int(not writes), cut_static=int(len(set(states)) == 1),
            cut_single=int(not stats['turns']), cut_long=int(longest >= 32),
            cut_half_static=int(stats['turns'] > 0 and 2*stats['unchanged'] >= stats['turns']),
            cut_half_repeat=int(stats['turns'] >= 2 and 2*stats['repeated'] >= stats['turns']-1),
            cut_multi=int(stats['turns'] >= 2), cut_many=int(stats['turns'] >= 10)))
    return stats


def normalized(lines):
    for line in lines:
        fields = line.split()
        if fields[0] == 'trace':
            continue
        if fields[0] in ('point', 'end'):
            fields.pop()  # CPU time
        if fields[0] == 'config' and '--trace-final' in fields:
            fields.remove('--trace-final')
        yield fields


def final_checkpoint(lines):
    # Replays without intermediate evaluations have different interval counters.
    # Compare the cumulative counters and every directional evaluation instead.
    rows = list(normalized(lines))
    start = max(i for i, r in enumerate(rows) if r[0] == 'point')
    return [rows[start][:8], rows[start][-1], *rows[start+1:]]


def replay(path, factorial=False):
    lines = path.read_text().splitlines()
    flags = EXPERIENCE_FLAGS if factorial else []
    points = [POINTS[-1]] if factorial else POINTS
    require(lines[0].split() == ['config', *path.stem.split('_'), *LIMITS, *flags,
                                 '--trace-final', '--curve', *map(str, points)], path)
    n = int(path.stem.split('_')[-4])
    root = Path('raw/factorial' if factorial else 'raw/limited')
    original = (root / path.name).read_text().splitlines()
    if factorial:
        require(original[0].split() == ['config', *path.stem.split('_'), *LIMITS, *flags,
                                        '--curve', *map(str, POINTS)], path)
        require(final_checkpoint(lines) == final_checkpoint(original), path)
    else:
        require(list(normalized(lines)) == list(normalized(original)), path)
    require(lines[-1].startswith('end curve '), path)
    groups = defaultdict(Counter)
    events = (line.split() for line in lines if line.startswith('trace '))
    for k, x, g, i in product(range(160), range(4), range(4), range(n)):
        j = (i+1+k%(n-1)) % n
        trial = []
        for mode in range(3):
            record = next(events)
            require(list(map(int, record[1:7])) == [k, x, g, i, j, mode], path)
            parts = record[7:]
            stats = decode(x, g, parts)
            groups[x == g, mode, i, j].update(stats)
            trial.append((stats, parts))
        require(len({p[0].split(':')[0] for _, p in trial}) == 1, trial)
        if x != g:
            yield k, x, g, i, trial
    require(next(events, None) is None, path)
    final = final_checkpoint(lines)
    evaluations = [v for v in final[3:] if v[0] == 'eval']
    require(len(evaluations) == 4*n*(n-1), path)
    for fields in evaluations:
        tag, matched, mode, i, j, *values = fields
        require(tag == 'eval', path)
        actual = groups[int(matched), int(mode), int(i), int(j)]
        require([actual[k] for k in CHECK] == list(map(int, values)), (path, fields, actual))


DETAIL = CHECK + ['first_unchanged', 'first_empty', 'speech_end', 'action_end',
                  'cut_turns', 'cut_writes', 'cut_empty', 'cut_repeat', 'cut_unchanged',
                  'cut_no_goal', 'cut_never_touched', 'cut_pending_goal', 'cut_no_writes', 'cut_static',
                  'cut_single', 'cut_long', 'cut_multi', 'cut_many', 'cut_half_static', 'cut_half_repeat']


# Illustrative cases chosen after inspecting the observed failures.
CASES = {('energy_mean_none', 101): (7, 3, 1, 0),
         ('rnn_map_none', 100): (27, 1, 2, 1)}


def example(model, seed, k, x, g, i, mode, parts):
    time = 0
    for turn, part in enumerate(parts, 1):
        old = x
        actions = ''
        refused = ''
        if part == '.':
            message = 'EOS'
        elif '!' in part:
            message, refused = part.split('!')
            time += len(message)
        else:
            message, actions = part.split(':')
            if turn == len(parts):
                actions, refused = actions[:-1], 'LR'[int(actions[-1])//2]+str(int(actions[-1])%2)
            time += len(message) + len(actions)
        sequence = []
        for action in actions:
            x = change(x, action)
            sequence.append('LR'[int(action)//2]+str(int(action)%2))
        yield dict(model=model, seed=seed, repeat=k, speaker=i, goal=f'{g:02b}',
                   branch=MODES[mode], turn=turn, before=f'{old:02b}', message=message,
                   writes=' '.join(sequence), after=f'{x:02b}', time=time, refused=refused)


def analyze():
    version = TRACE/'version'
    archived = '1d583646564adee10c02e5052ba3b9233c2664fd589ebe977c58d88a3fb2847a'
    if hashlib.sha256(version.read_bytes()).hexdigest() != archived:
        for line in version.read_text().splitlines():
            digest, file = line.split()
            require(hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file)
    by_run = []
    examples = []
    conditional = []
    by_task = []
    for model, seed in product(METHODS, SEEDS):
        total = [Counter() for _ in MODES]
        tasks = defaultdict(Counter)
        first_messages = defaultdict(Counter)
        path = TRACE/f'{model}_1_2_1_0_{seed}.txt'
        for k, x, g, i, trial in replay(path):
            for mode, (stats, parts) in enumerate(trial):
                if CASES.get((model, seed)) == (k, x, g, i):
                    examples.extend(example(model, seed, k, x, g, i, mode, parts))
                total[mode].update(stats)
                tasks[i, x, g, mode].update(stats)
                first = parts[0].split(':')[0]
                obs = first_messages[i, x, g, first, mode]
                obs.update(stats)
                if stats['dialogue_cuts']:
                    total[mode]['other_success'] += trial[0][0]['last']
                    total[mode]['other_cut'] += trial[0][0]['dialogue_cuts']
                if ':' in parts[0]:
                    total[mode]['first_response_changed'] += parts[0] != trial[0][1][0]
                total[mode]['first_only_here'] += stats['first'] and not trial[0][0]['first']
                total[mode]['first_only_other'] += not stats['first'] and trial[0][0]['first']
        with (TRACE/(path.stem+'.csv')).open('w') as dest:
            writer = csv.writer(dest)
            writer.writerow(['speaker','x','g','first_message','mode',*DETAIL])
            for key, stats in first_messages.items():
                writer.writerow([*key, *[stats[k] for k in DETAIL]])
        if (model, seed) in CASES:
            for (i, x, g, msg, mode), obs in sorted(first_messages.items()):
                if x == CASES[model, seed][1] and msg == 'b':
                    conditional.append(dict(model=model, seed=seed, speaker=i,
                                            initial=f'{x:02b}', goal=f'{g:02b}', message=msg,
                                            branch=MODES[mode], **{k: obs[k] for k in
                                            ['n', 'first_empty', 'end_00', 'end_01', 'end_10',
                                             'end_11', 'last', 'dialogue_cuts']}))
        for mode, name in enumerate(MODES):
            row = dict(model=model, seed=seed, branch=name)
            row.update({key: total[mode][key] for key in DETAIL + ['other_success','other_cut','first_response_changed',
                                                       'first_only_here','first_only_other']})
            by_run.append(row)
        for (i, x, g, mode), stats in tasks.items():
            by_task.append(dict(model=model, seed=seed, speaker=i, x=x, goal=g,
                                branch=MODES[mode], **{key: stats[key] for key in DETAIL}))
    write('dialogue_examples.csv', examples)
    write('first_response.csv', conditional)
    write('dialogue_summary.csv', by_run)
    write(TRACE/'tasks.csv', by_task)


def accuracy():
    output = []

    def add(condition, model, t, group):
        row = dict(condition=condition, model=model, rounds=t, populations=len(group),
                   per_branch=sum(int(v['other_n']) for v in group))
        for metric in METRICS:
            values = [int(v[metric])/int(v[metric.split('_')[0]+'_n']) for v in group]
            row[metric] = mean(values) if values else None
            row[metric+'_sd'] = stdev(values) if len(values) > 1 else None
        output.append(row)

    # v1 only recorded full self-dialogue outcomes at three checkpoints.
    with open('../v1.0/results.csv') as src:
        groups = defaultdict(list)
        for v in csv.DictReader(src):
            if v['status'] == 'complete' and v['self_mismatch_success']:
                r = dict(zip(METRICS, [v[k] for k in ('partner_hits', 'self_hits',
                             'mismatch_success', 'self_mismatch_success')]))
                r['other_n'] = r['self_n'] = v['mismatch']
                groups[int(v['step'])].append(r)
        for t in sorted(groups):
            add('v1.0', 'direct', t, groups[t])

    # Short runs only have partial counts after a budget-dependent selection.
    with open('results.csv') as src:
        groups = defaultdict(list)
        for v in csv.DictReader(src):
            setting = v['run'].rsplit('_', 1)[0]
            if v['outcome'] != 'budget':
                groups[setting].append(v)
            else:
                groups.setdefault(setting, [])
        for key, group in groups.items():
            add('short_partial', key, 35, group)

    for filename in ['curves', 'limited']:
        with open(filename+'.csv') as src:
            data = list(csv.DictReader(src))
        for m, t in product([*METHODS, 'all'], POINTS):
            group = [v for v in data if int(v['rounds']) == t and not v['interrupted']
                     and (m == 'all' or m == v['model'])]
            add(filename, m, t, group)
    write('four_way.csv', output)


if __name__ == '__main__':
    accuracy()
    analyze()
