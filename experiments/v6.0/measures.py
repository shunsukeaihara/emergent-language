"""Dialogue-weighted distributions. Missing outcomes retain denominator mass."""

from collections import Counter, defaultdict
from statistics import mean
from itertools import combinations, product


def dist(x, g):
    return abs(x // 4 - g // 4) + abs(x % 4 - g % 4)


def dot(p, q):
    return sum(v * q.get(m, 0) for m, v in p.items())


def distribution(values, conditional=False):
    c = Counter(v for v in values if v is not None)
    return {
        m: n / (sum(c.values()) if conditional else len(values)) for m, n in c.items()
    }


def average(rows):
    a = Counter()
    for r in rows:
        a.update(r)
    return {m: n / len(rows) for m, n in a.items()}


def within(rows):
    n = len(rows)
    p = average(rows)
    return (n * n * dot(p, p) - sum(dot(r, r) for r in rows)) / (n * (n - 1))


def loop(turns):
    seq = [t for t in turns if t[-1] != None]
    for b in range(1, len(seq)):
        for n in range(1, min(b, len(seq) - b) + 1):
            if seq[b - n][0] == seq[b][0] and seq[b - n : b] == seq[b : b + n]:
                return b - n, n


def observations(data, conditional=False):
    words, stops, hits = [defaultdict(list) for _ in range(3)]
    for (i, j, x, g, k), (turns, t, r, s) in data.items():
        if x == g:
            continue
        w, l, h = [defaultdict(list) for _ in range(3)]
        for pos, m, a, path, y in turns:
            if pos != g:
                w[i, j, pos, g].append(m)
                h[i, j, pos, g].append(m if y == g else None)
            if m:
                l[j, pos, m].append(y)
        for key, v in w.items():
            if conditional and not any(v):
                continue
            words[key].append(distribution(v, conditional))
            hits[key].append(
                distribution([u for u, z in zip(h[key], v) if z or not conditional])
            )
        for key, v in l.items():
            stops[key].append(distribution(v))
    return words, stops, hits


agents = range(3)
pairs = list(combinations(agents, 2))
directions = [(i, j) for i in agents for j in agents if i != j]


def avg(xs):
    xs = list(xs)
    return mean(xs) if xs else None


def metrics(data, conditional=False):
    words, stops, hits = observations(data, conditional)
    result = {}
    listener = {}
    for x, m in {(x, m) for j, x, m in stops}:
        if all(len(stops[j, x, m]) >= 2 for j in agents):
            p = [average(stops[j, x, m]) for j in agents]
            listener[x, m] = mean(dot(p[i], p[j]) for i, j in pairs)
    result["L"] = avg(listener.values())
    result["common"] = len(listener)
    result["total_keys"] = len({(x, m) for j, x, m in stops})
    result["coverage"] = mean(
        (x, m) in listener
        for (_, _, start, g, _), (turns, *_) in data.items()
        if start != g
        for x, m, *_ in turns
        if m
    )
    for near in (False, True):
        buckets = defaultdict(list)
        for x in range(16):
            goals = [g for g in range(16) if g != x and (not near or dist(x, g) == 1)]
            p = {}

            def record(name, key, v):
                if v is not None:
                    buckets[name].append(v)
                    buckets[name + str(key)].append(v)

            for i in agents:
                contrasts = []
                for g in goals:
                    js = [j for j in agents if i != j]
                    rows = [words[i, j, x, g] for j in js]
                    for j, r in zip(js, rows):
                        if len(r) >= 2:
                            record("partner", 10 * i + j, within(r))
                    if min(map(len, rows)) < 2:
                        continue
                    a, b = map(average, rows)
                    p[i, g] = average([a, b])
                    c = (within(rows[0]) + within(rows[1]) + 2 * dot(a, b)) / 4
                    record("C", i, c)
                    contrasts.append(c)
                if len(contrasts) == len(goals):
                    record(
                        "D",
                        i,
                        mean(contrasts)
                        - mean(
                            dot(p[i, g], p[i, h]) for g, h in combinations(goals, 2)
                        ),
                    )
            for i, j in pairs:
                common = [g for g in goals if (i, g) in p and (j, g) in p]
                for g in common:
                    record("P", 10 * i + j, dot(p[i, g], p[j, g]))
                for g, h in product(common, repeat=2):
                    if g != h:
                        record("other", 10 * i + j, dot(p[i, g], p[j, h]))
            for g in goals:
                q = {
                    (i, j): average(hits[i, j, x, g])
                    for i, j in directions
                    if hits[i, j, x, g]
                }
                for u, v in combinations(q, 2):
                    if u[0] != v[0] and u[1] != v[1]:
                        buckets["J"].append(dot(q[u], q[v]))
        for k, v in buckets.items():
            name = ("near_" if near else "all_") + k
            result[name] = mean(v)
            result[name + "_n"] = len(v)
    return result, listener
