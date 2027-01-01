"""Validate a saved experiment 5 run and derive diagnostics without training."""
import math
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'v4.0'))
from records import BITS, FIELDS4, read_histogram, require, summarize_hist, write
from analyze import ratio, wilson

POINTS = (0, 35, 100, 300, 600, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 7000, 10000)
STATES = range(4)
WORDS = range(6)
CONTEXTS = list(product(BITS, STATES))
CHANGES = [(2,'left'),(1,'right'),(3,'both')]


def arguments(seed, k, points=POINTS, draws=512):
    return (f'rnn map none 1 2 1 0 {seed} --max-message 2 --max-time 64 --counts '
            f'--independent-partners --reinstruct 0 --streams trial --require-start-rounds {k} '
            '--eval-required-start --eval-initial --message-probabilities '
            f'--probe-draws-per-half {draws} --task-counts --histogram --swap-all '
            '--swap-same --curve').split() + list(map(str, points[1:]))


def take(rows, tag, *key):
    prefix = [tag, *map(str, key)]
    require(rows and rows[-1][:len(prefix)] == prefix, (prefix, rows[-1:] or 'missing'))
    return rows.pop()[len(prefix):]


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-7)


def evaluation(rows, info, required):
    stats = {}
    for matched, own, i in product(BITS, repeat=3):
        fields = take(rows, 'required' if required else 'eval', matched, own, i, 1-i)
        v = dict(zip(FIELDS4, map(int, fields), strict=True))
        require(min(v.values()) >= 0 and v['n'] == (640 if matched else 1920)
                and v['fast'] <= v['first'] == v['last'] <= v['n']-v['message_cuts']-v['dialogue_cuts']
                and v['time'] <= 64*v['n'] and (not required or not v['silent']), info)
        stats[matched, own, i] = v
    if not required:
        experience = take(rows, 'experience', 0)
        require(len(experience) == 4 and list(map(int, experience[::2])) ==
                [32*info['rounds']]*2, info)
        info_choices = list(map(int, experience[1::2]))
    else:
        info_choices = None
    # Reuse the experiment 4 histogram checks on the second evaluation too.
    if required:
        for row in reversed(rows):
            if row[0] != 'required_hist':
                break
            row[0] = 'hist'
    hist = read_histogram(rows, 2, stats)
    groups = {}
    for matched, own in product(BITS, repeat=2):
        v = {f: sum(stats[matched,own,i][f] for i in BITS) for f in FIELDS4}
        v.update(summarize_hist(hist, matched, own))
        require(v['eligible'] == v['utterances'] == v['n']-v['silent']-v['message_cuts']
                and v['first_action_cuts'] == v['dialogue_cuts']
                and v['first_message_cuts'] == v['message_cuts']
                and v['time'] == v['writes']+v['first_symbols']+2*v['message_cuts'], info)
        groups[matched,own] = dict(**info, required=required, matched=matched, own=own,
                                  **v, all_first=None, same_first=None,
                                  all_changed=None, same_changed=None)
    return groups, hist, info_choices


def swaps(rows, groups):
    for same, own in product(BITS, repeat=2):
        v = groups[0,own]
        name = 'same' if same else 'all'
        n, first, eligible, changed, fixed = map(int, take(rows, 'swap', same, own))
        require(n == v['n'] and 0 <= first <= eligible == v['eligible']
                and fixed == (eligible-v['alternative'] if same else 0)
                and abs(first-v['first']) <= changed <= eligible-fixed, v)
        v[name+'_first'] = first
        v[name+'_changed'] = changed
        require(changed == groups[0,0][name+'_changed'], v)


def breadth(hist):
    wins, silent = Counter(), Counter()
    for ((i,j,x,g), word), values in hist.items():
        if i != j and x != g:
            wins[i,x,g] += values[1+g]
            if word == '.':
                silent[i,x,g] += sum(values)
    require(len(wins) == 24, wins)
    return dict(solved=sum(n >= 144 for n in wins.values()),
                mostly_silent=sum(n >= 144 for n in silent.values()),
                always_silent=sum(n == 160 for n in silent.values()),
                all_three=sum(all(wins[i,x,g] >= 144 for g in STATES if x != g)
                              for i,x in CONTEXTS),
                **{key: sum(n for (i,x,g), n in wins.items() if x^g == mask)/1280
                   for mask,key in [(2,'left'),(1,'right'),(3,'both_bits')]})


def speaker(goals):
    # Three equiprobable goals, no renormalization after silence or truncation.
    c = mean(sum(p) for p in goals)
    d = sum(map(max, zip(*goals)))/3
    length = (max(sum(p[:2]) for p in goals) + max(sum(p[2:]) for p in goals))/3
    require(length <= d+1e-12 and d <= c+1e-12 and length <= 2/3+1e-12, goals)
    return c, d, length


def listener(halves, x, draws):
    total = 0
    for h in BITS:
        for g in STATES:
            if x != g:
                # max returns the first index on ties, in the declared word order.
                selected = max(WORDS, key=lambda w: halves[h][w][1+g])
                total += halves[1-h][selected][1+g]
    return total/(6*draws)


def stop_distributions(halves, x, draws):
    # Descriptive only. Pool the halves without selecting a preferred word.
    distributions = [[(a+b)/(2*draws) for a,b in zip(*pair)] for pair in zip(*halves)]
    return dict(probe_x=mean(p[1+x] for p in distributions),
                probe_cut=mean(p[0] for p in distributions),
                probe_tv=mean(sum(abs(a-b) for a,b in zip(p,q))/2
                              for p,q in combinations(distributions,2)))


def diagnostics(rows, draws):
    mass, probes = {}, {}
    for required, i, x, g in product(BITS, BITS, STATES, STATES):
        p = list(map(float,take(rows, 'mass', required,i,x,g)))
        require(len(p) == 8 and all(0 <= a <= 1 for a in p) and
                abs(sum(p)-1) <= 1e-12 and (not required or p[0] == 0), p)
        if required:
            free = mass[0,i,x,g]
            require(all(abs(a - b*(1-free[0])) <= 1e-12
                        for a,b in zip(free[1:],p[1:])), p)
        mass[required,i,x,g] = p
    for j,x,w,h in product(BITS, STATES, WORDS, BITS):
        counts = list(map(int,take(rows,'probe',j,x,w,h)))
        require(len(counts) == 5 and min(counts) >= 0 and sum(counts) == draws, counts)
        probes[j,x,w,h] = counts
    contexts = {}
    for i,x in CONTEXTS:
        halves = [[probes[1-i,x,w,h] for w in WORDS] for h in BITS]
        v = dict(B=listener(halves,x,draws), **stop_distributions(halves,x,draws))
        for mask,key in CHANGES:
            v['silent_'+key] = mass[0,i,x,x^mask][0]
        for required in BITS:
            goals = [mass[required,i,x,g][1:7] for g in STATES if g != x]
            c,d,length = speaker(goals)
            prefix = 'forced_' if required else ''
            for k, z in [('C',c),('D',d),('L',length),('C_minus_D',c-d),('D_minus_L',d-length)]:
                v[prefix+k] = z
        contexts[i,x] = v
    return contexts


def training(rows, info, steps, choices, totals, prev):
    time, wins, payoff, grad, update, interval, messages, symbols, writes, dg, du, dist, ns, mc, ac = totals
    count = Counter()
    exposure = {}
    v = dict(**info, interval_trials=32*steps, trials=32*info['rounds'], wins=wins,
             time=time, cpu_s=ns/1e9, messages=messages, symbols=symbols, writes=writes,
             reward=ratio(interval,32*steps), displacement=math.sqrt(dist/2))
    for i in BITS:
        gr, up, num = take(rows,'norms',i)
        require(int(num) == choices[i] and int(num) >= 0, info)
        v[f'choices{i}'] = int(num)
        for key, value in [('grad',float(gr)),('update',float(up))]:
            require(math.isfinite(value) and value >= 0, info)
            count[key] += value
            v[f'{key}_rms{i}'] = math.sqrt(value/steps) if steps else None
        for x,g in product(STATES,repeat=2):
            *counts, reward = take(rows,'task',i,x,g)
            silent, cut, *data = map(int,counts)
            words, w, ends = data[:6], data[6], data[7:]
            received = sum(words)
            require(len(ends) == 5 and min(map(int,counts)) >= 0 and
                    silent+cut+received == steps and sum(ends) == received and
                    (info['rounds'] > info['k'] or not silent) and
                    abs(float(reward)) <= steps+1e-8, info)
            count.update(silent=silent, unfinished=cut, received=received,
                         action_cuts=ends[0], writes=w, payoff=float(reward),
                         wins=ends[1+g]+silent*(x==g),
                         symbols=sum(words[:2])+2*(sum(words[2:])+cut))
            if x != g:
                exposure[i,x,g] = received
                count.update(mismatch_received=received, mismatch_silent=silent,
                             unserved=int(not received))
    require((messages,symbols,writes) == (count['received'],count['symbols'],count['writes'])
            and time == prev['time']+symbols+writes and wins == prev['wins']+count['wins']
            and mc == prev['mc']+count['unfinished'] and ac == prev['ac']+count['action_cuts']
            and ns > prev['ns'] and close(interval,count['payoff']) and close(dg,3600*du)
            and close(dg,count['grad']) and close(du,count['update']), info)
    for name, total, delta in [('payoff',payoff,interval),('grad',grad,dg),('update',update,du)]:
        require(math.isfinite(total) and close(total-prev[name],delta), info)
        prev[name] = total
    for key,value in dict(time=time,wins=wins,mc=mc,ac=ac,ns=ns).items():
        prev[key] = value
    for key in ('silent','unfinished','action_cuts','mismatch_received','mismatch_silent','unserved'):
        v[key] = count[key] if steps else None
    return v, exposure


def read_run(path, seed, k, points=POINTS, draws=512):
    rows = [line.split() for line in reversed(path.read_text().splitlines())]
    require(rows and all(rows) and rows[0][:2] == ['end','curve'] and
            take(rows,'config') == arguments(seed,k,points,draws), path)
    train, runs, metrics, trajectories = [], [], [], {pair: [] for pair in CONTEXTS}
    prev = Counter()
    previous = 0
    for point in points:
        info = dict(seed=seed,k=k,rounds=point)
        fields = take(rows,'point',point,32*point)
        require(len(fields) == 13, info)
        point_values = [int(t) if j in (0,1,6,7,8,12) else float(t)
                        for j,t in enumerate(fields)]
        cuts = list(map(int,take(rows,'cuts')))
        free, hist, choices = evaluation(rows,info,0)
        if point == points[-1]:
            swaps(rows,free)
        interval, exposure = training(rows,info,point-previous,choices,point_values+cuts,prev)
        train.append(interval)
        previous = point
        forced, other_hist, _ = evaluation(rows,info,1)
        for key, values in hist.items():
            if key[1] != '.':
                require(key in other_hist and all(a <= b for a,b in zip(values,other_hist[key])),info)
        for pair, a in free.items():
            b = forced[pair]
            require((0 <= b['first']-a['first'] <= a['silent']) if not pair[0] else
                    (0 <= a['first']-b['first'] <= a['silent']), info)
        runs.extend([*free.values(),*forced.values()])
        contexts = diagnostics(rows,draws)
        for (i,x), v in contexts.items():
            received = {'received_'+key: exposure[i,x,x^mask] for mask,key in CHANGES}
            trajectories[i,x].append(v | received)
        averages = {key: mean(v[key] for v in contexts.values()) for key in contexts[0,0]}
        metrics.append(dict(**info, **breadth(hist), **averages))
    ns, = map(int,take(rows,'end','curve'))
    require(not rows and prev['ns'] <= ns <= 900*10**9, path)
    return train, runs, metrics, trajectories, ns/1e9
