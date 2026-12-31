"""Compare message choices of speakers facing the same initial state and goal."""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from dialogue_analysis import TRACE, replay, final_checkpoint
from factorial import METHODS, SEEDS, SETTINGS, verify_version
from summarize_curves import LIMITS, EXPERIENCE_FLAGS
from summarize import require, write

EXTRA = Path('raw/vocabulary')
TASKS = [(x, g) for x in range(4) for g in range(4) if x != g]


def majority(counts):
    # Always use 160 trials, including empty and interrupted first messages.
    return next((m for m, v in counts.items() if v > 80), '')


def analyze_run(condition, model, seed):
    n, d, s = SETTINGS[condition]
    new = condition != '2D'
    path = (EXTRA if new else TRACE)/f'{model}_1_{n}_{d}_{s}_{seed}.txt'
    messages = defaultdict(Counter)
    visits = Counter()
    solo, partner = defaultdict(Counter), defaultdict(Counter)
    first_response = defaultdict(Counter)
    for k, x, g, i, trial in replay(path, factorial=new):
        j = (i+1+k%(n-1)) % n
        visits[i, x, g] += 1
        msg = trial[0][1][0]
        if ':' in msg:
            m = msg.split(':')[0]
            messages[i, x, g][m] += 1
            first_response[i, x, g, m, i].update(trial[1][0])
            first_response[i, x, g, m, j].update(trial[0][0])
            # Compare listeners on exactly the trials assigned to this partner.
            for mode in (1, 2):
                first_response[i, x, g, m, j, mode].update(trial[mode][0])
        solo[i, x, g].update(trial[1][0])
        partner[i, j, x, g].update(trial[0][0])
    require(len(visits) == n*12 and set(visits.values()) == {160}, path)
    words = {key: majority(messages[key]) for key in visits}
    full = {i: sum(solo[i, x, g]['last'] for x, g in TASKS) for i in range(n)}
    task_rows = []
    pair_rows = []
    for i, j in combinations(range(n), 2):
        key = dict(condition=condition, model=model, seed=seed, i=i, j=j)
        high = min(full[i], full[j]) >= 1728
        pair = dict(**key, self_i=full[i]/1920, self_j=full[j]/1920,
                    high_pair=int(high), comparable=0, different=0, high_tasks=0,
                    high_different=0, goal_specific=0, reversed_pairs=0)
        for x, g in TASKS:
            a, b = words[i, x, g], words[j, x, g]
            comparable = bool(a and b)
            different = comparable and a != b
            success = min(solo[i, x, g]['last'], solo[j, x, g]['last']) >= 144
            varied = all(len({words[h, x, y] for y in range(4) if y != x} - {''}) >= 2
                         for h in (i, j))
            reverse = [y for y in range(4) if y not in (x, g) and different
                       and words[i, x, y] == b and words[j, x, y] == a]
            pair['comparable'] += comparable
            pair['different'] += different
            pair['high_tasks'] += success
            pair['high_different'] += success and different
            pair['goal_specific'] += success and different and varied
            pair['reversed_pairs'] += sum(y > g for y in reverse)
            row = dict(**key, initial=f'{x:02b}', goal=f'{g:02b}', high_task=int(success),
                       different=int(different), both_vary=int(varied),
                       reversed_goals=' '.join(f'{y:02b}' for y in reverse))
            for label, h, listener, m in [('i', i, j, a), ('j', j, i, b)]:
                row[label+'_message'] = m
                row[label+'_count'] = messages[h, x, g][m] if m else None
                for branch, stats, actor in [('self', solo[h, x, g], h),
                                             ('other', partner[h, listener, x, g], listener)]:
                    prefix = label+'_'+branch+'_'
                    row[prefix+'n'] = stats['n']
                    row[prefix+'first'] = stats['first']
                    row[prefix+'last'] = stats['last']
                    row[prefix+'fast'] = stats['fast']
                    row[prefix+'time'] = stats['time']
                    selected = first_response[h, x, g, m, actor]
                    for field in ('n', 'first', 'last', 'end_00', 'end_01', 'end_10', 'end_11'):
                        row[prefix+'word_'+field] = selected[field] if m else None
                for mode, name in [(1, 'matched_self'), (2, 'paired_self')]:
                    matched = first_response[h, x, g, m, listener, mode]
                    require(matched['n'] == row[label+'_other_word_n'] or not m, key)
                    for field in ('first', 'last'):
                        row[f'{label}_{name}_word_{field}'] = matched[field] if m else None
            task_rows.append(row)
        pair_rows.append(pair)
    return task_rows, pair_rows


def direct_counts():
    root = Path('raw/direct')
    verify_version(root)
    data = {}
    for n, model in product([2, 3], METHODS):
        file = root/f'{model}_1_{n}_1_1_100.txt'
        lines = file.read_text().splitlines()
        require(lines[0].split() == ['config', *file.stem.split('_'), *LIMITS,
                                      *EXPERIENCE_FLAGS, '--direct-final', '--curve', '10000'], file)
        original = (Path('raw/factorial')/file.name).read_text().splitlines()
        require(final_checkpoint(lines) == final_checkpoint(original), file)
        for line in lines:
            if not line.startswith('direct '):
                continue
            i, x, g, size, hits, writes = map(int, line.split()[1:])
            key = (f'{n}S', model, i, x, g)
            require(key not in data and 0 <= i < n and 0 <= x < 4 and 0 <= g < 4 and
                    size == 160 and 0 <= hits <= size and writes >= 0, file)
            data[key] = hits
    require(len(data) == 5*len(METHODS)*16, 'missing direct evaluations')
    return data


def overview(tasks, pairs):
    """Count pair-task observations. Three pairs in one population overlap."""
    for name, seeds in [('2D', SEEDS), *((c, [100]) for c in SETTINGS)]:
        def selected(rows):
            return [r for r in rows if r['condition'] == name and r['seed'] in seeds]

        group = selected(pairs)
        rows = selected(tasks)
        high = [r for r in rows if r['high_task']]
        stable = [r for r in high if r['i_message'] and r['j_message']]
        different = [r for r in stable if r['different']]
        result = dict(condition=name, seeds=len(seeds), pairs=len(group), tasks=len(rows),
                      high_tasks=len(high), high_comparable=len(stable),
                      high_different=len(different),
                      goal_specific=sum(r['both_vary'] for r in different),
                      reversed_pairs=sum(p['reversed_pairs'] for p in group))
        strong = [p for p in group if p['high_pair']]
        result.update(high_pairs=len(strong),
                      strong_comparable=sum(p['comparable'] for p in strong),
                      strong_different=sum(p['different'] for p in strong))
        for branch in ('self', 'other'):
            for measure in ('n', 'first', 'last'):
                key = f'{branch}_word_{measure}'
                result[key] = sum(r[side+'_'+key] for r in different for side in ('i', 'j'))
        direct = [r for r in rows if r['i_direct'] is not None]
        direct_high = [r for r in direct if min(r['i_direct'], r['j_direct']) >= 144]
        result.update(direct_high=len(direct_high) if direct else None,
                      direct_comparable=sum(bool(r['i_message'] and r['j_message'])
                                            for r in direct_high) if direct else None,
                      direct_different=sum(r['different'] for r in direct_high) if direct else None,
                      direct_and_self_different=sum(r['different'] * r['high_task']
                                                    for r in direct_high) if direct else None)
        yield result


def main():
    verify_version(EXTRA, 'f4f8c1688e9037d7a5f7af9976ac442cd334bd23ae46b81367e5ef4cd09b54a2')
    direct = direct_counts()
    tasks, pairs = [], []
    for condition, model in product(SETTINGS, METHODS):
        for seed in SEEDS if condition == '2D' else [100]:
            a, b = analyze_run(condition, model, seed)
            tasks.extend(a)
            pairs.extend(b)
    require(len(pairs) == 90 and len(tasks) == 1080, 'unmatched population')
    for row in tasks:
        for side in ('i', 'j'):
            key = (row['condition'], row['model'], row[side],
                   int(row['initial'], 2), int(row['goal'], 2))
            row[side+'_direct'] = direct.get(key)
    write('direct_tasks.csv', [
        dict(condition=c, model=m, seed=100, actor=i, initial=f'{x:02b}',
             goal=f'{g:02b}', n=160, successes=hits)
        for (c, m, i, x, g), hits in sorted(direct.items())])
    write('vocabulary_summary.csv', list(overview(tasks, pairs)))
    write('vocabulary_pairs.csv', pairs)
    write('vocabulary_tasks.csv', tasks)


if __name__ == '__main__':
    main()
