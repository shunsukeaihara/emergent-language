"""Read completed runs only. Validate settings, denominators and first responses."""
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'v2.0'))
from summarize import FIELDS, require, write
from summarize_curves import POINTS, CUT_FIELDS

BITS = (0, 1)
STAGES = {'pilot': (399,), 'explore': range(400, 408), 'verify': range(500, 530)}
FIELDS4 = FIELDS + CUT_FIELDS + ['writes', 'utterances']


def read_histogram(rows, limit, stats):
    hist = {}
    coverage = Counter()
    messages = [Counter(), Counter()]
    first = Counter()
    silence = Counter()
    while rows and rows[-1][0] == 'hist':
        _, i, j, x, g, word, *counts = rows.pop()
        i, j, x, g = key = tuple(map(int, [i, j, x, g]))
        require(i in BITS and j in BITS and x in range(4) and g in range(4), key)
        require(word == '.' or (re.fullmatch('[ab]+!?', word) and
                len(word.rstrip('!')) <= limit and
                (not word.endswith('!') or len(word) == limit+1)), word)
        values = list(map(int, counts))
        n = sum(values)
        require(len(values) == 5 and min(values) >= 0 and n > 0 and
                (key, word) not in hist, (key, word))
        hist[key, word] = values
        coverage[key] += n
        messages[i == j][i, x, g, word] = n
        group = (int(x == g), int(i == j), i)
        first[group] += values[1+g]
        if word == '.':
            require(values[1+x] == n, key)
            silence[group] += n
        if word.endswith('!'):
            require(values[0] == n, key)
    require(len(coverage) == 64 and set(coverage.values()) == {160}, coverage)
    require(messages[0] == messages[1], 'different first messages')
    for k, v in stats.items():
        require(first[k] == v['first'] and silence[k] == v['silent'], k)
    return hist


def summarize_hist(hist, matched, own):
    words = set()
    pool = defaultdict(Counter)
    eligible = symbols = msg_cut = act_cut = 0
    for ((i, j, x, g), word), values in hist.items():
        if (x == g) != matched or (i == j) != own or word == '.':
            continue
        n = sum(values)
        if word.endswith('!'):
            msg_cut += n
            continue
        words.add(word)
        pool[i, j, x, len(word)][word] += n
        symbols += len(word)*n
        eligible += n
        act_cut += values[0]
    alternative = sum(sum(v.values()) for v in pool.values() if len(v) > 1)
    return dict(eligible=eligible, alternative=alternative, words=len(words),
                first_symbols=symbols, first_message_cuts=msg_cut,
                first_action_cuts=act_cut)


def read_run(path, seed, repeat, limit):
    rows = [s.split() for s in reversed(path.read_text().splitlines())]
    require(rows and all(rows) and rows[0][:2] == ["end", "curve"], path)
    expected = (f'config rnn map none 1 2 1 0 {seed} --max-message {limit} --max-time 64 '
                f'--counts --independent-partners --reinstruct {repeat} --streams trial '
                '--histogram --swap-all --swap-same --curve').split()
    require(rows.pop() == expected + list(map(str, POINTS)), path)
    training, evaluation = [], []
    previous = total = cpu = 0
    prior_cuts = (0, 0)
    prior_sums = (0., 0., 0.)
    for point in POINTS:
        info = dict(seed=seed, repeat=repeat, limit=limit, rounds=point)
        (tag, t, trials, time, wins, ret, grad, update, reward, messages, symbols,
         writes, g, u, displacement, ns) = rows.pop()
        n = 32*point
        steps = point-previous
        require(tag == 'point' and int(t) == point and int(trials) == n and
                int(time) == total+int(symbols)+int(writes) <= 64*n and
                min(int(messages), int(symbols), int(writes), int(wins)) >= 0 and
                int(ns) > cpu and all(math.isfinite(float(v)) for v in
                [ret, grad, update, reward, g, u, displacement]) and
                math.isclose(float(g), 3600*float(u), rel_tol=1e-8), info)
        sums = tuple(map(float, (ret, grad, update)))
        require(all(math.isclose(end-start, float(delta), rel_tol=1e-8, abs_tol=1e-8)
                    for start, end, delta in zip(prior_sums, sums, (reward, g, u))), info)
        prior_sums = sums
        tag, a, b = rows.pop()
        cuts = (int(a), int(b))
        require(tag == 'cuts' and all(x >= y for x,y in zip(cuts, prior_cuts))
                and sum(cuts)+int(wins) <= n, info)
        previous, total, cpu, prior_cuts = point, int(time), int(ns), cuts
        stats = {}
        for matched, own, i in product(BITS, repeat=3):
            tag, m, o, speaker, partner, *data = rows.pop()
            v = dict(zip(FIELDS4, map(int, data), strict=True))
            require(tag == 'eval' and list(map(int, [m,o,speaker,partner])) ==
                    [matched,own,i,1-i] and v['n'] == (640 if matched else 1920)
                    and min(v.values()) >= 0 and v['first'] <= v['n']
                    and v['fast'] <= v['last'] <= v['n']-sum(v[k] for k in CUT_FIELDS)
                    and v['writes'] <= v['time'] <= 64*v['n'] and
                    (repeat or v['first'] == v['last']), info)
            stats[matched, own, i] = v
        tag, solo, obs0, choices0, obs1, choices1 = rows.pop()
        require(tag == 'experience' and int(solo) == 0 and int(obs0) == int(obs1) == n
                and min(int(choices0), int(choices1)) > 0, info)
        training.append(dict(**info, trials=n, wins=int(wins), time=total, cpu_s=cpu/1e9,
                             message_cuts=cuts[0], dialogue_cuts=cuts[1],
                             choices0=int(choices0), choices1=int(choices1),
                             interval_trials=32*steps, messages=int(messages),
                             symbols=int(symbols), writes=int(writes),
                             reward=float(reward)/(32*steps),
                             grad_rms=math.sqrt(float(g)/(2*steps)),
                             update_rms=math.sqrt(float(u)/(2*steps)),
                             displacement=math.sqrt(float(displacement)/2)))
        hist = read_histogram(rows, limit, stats)
        groups = {}
        for matched, own in product(BITS, repeat=2):
            v = {k: sum(stats[matched,own,i][k] for i in BITS) for k in FIELDS4}
            v.update(summarize_hist(hist, matched, own))
            require(v['eligible']+v['silent']+v['first_message_cuts'] == v['n'] and
                    v['first_action_cuts'] <= v['dialogue_cuts'] and
                    v['first_message_cuts'] <= v['message_cuts'], info)
            if not repeat:
                require(v['utterances'] == v['eligible'] and
                        v['first_action_cuts'] == v['dialogue_cuts'] and
                        v['first_message_cuts'] == v['message_cuts'] and
                        v['time'] == v['writes']+v['first_symbols']+limit*v['message_cuts'], info)
            groups[matched,own] = dict(**info, matched=matched, own=own, **v,
                                       all_first=None, all_changed=None,
                                       same_first=None, same_changed=None)
        if point == POINTS[-1]:
            for same, own in product(BITS, repeat=2):
                tag, s, o, count, first, eligible, changed, no_alt = rows.pop()
                v = groups[0,own]
                name = 'same' if same else 'all'
                require(tag == 'swap' and (int(s),int(o)) == (same,own)
                        and int(count) == v['n'] and 0 <= int(first) <= int(eligible)
                        and int(eligible) == v['eligible']
                        and int(no_alt) == (v['eligible']-v['alternative'] if same else 0)
                        and 0 <= int(changed) <= int(eligible)-int(no_alt)
                        and abs(int(first)-v['first']) <= int(changed), info)
                v[name+'_first'] = int(first)
                v[name+'_changed'] = int(changed)
                require(not own or groups[0,0][name+'_changed'] == int(changed), info)
        evaluation.extend(groups.values())
    tag, mode, ns = rows.pop()
    require(tag == 'end' and mode == 'curve' and cpu <= int(ns) <= 900*10**9 and not rows, path)
    return training, evaluation, hist, int(ns)/1e9
