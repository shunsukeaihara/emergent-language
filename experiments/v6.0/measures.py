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
