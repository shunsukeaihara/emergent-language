"""Frozen G1 decision probabilities on observed paths only. No resampling."""

import struct, math, sys
from functools import lru_cache
from diagnose import *
from audit import config


def softmax(v):
    a = [math.exp(x - max(v)) for x in v]
    return tuple(x / sum(a) for x in a)


def xy(x):
    return ((2 * (x // 4) - 3) / 3, (2 * (x % 4) - 3) / 3)


def affine(w, b, k, v, out):
    return tuple(
        (w[b + i] if b else 0) + sum(w[k + i * len(v) + j] * x for j, x in enumerate(v))
        for i in range(out)
    )


def activate(v):
    return tuple(map(math.tanh, v))


def signal(id, step):
    bank = step // 5000
    base = root / str(id)
    data = read(root, id, step, step, bank + 2 * (bank >= 2046), True)[1]
    with (base / f"{step}.bin").open("rb") as f:
        assert f.readline().decode().strip() == config(root, id) + " " + str(step)
        assert int(config(root, id).split()[7]) == 1
        weights = [struct.unpack("=284d", f.read(284 * 8)) for _ in agents]

    @lru_cache(None)
    def encode(j, m):
        w = weights[j]
        h = (0,) * 4
        for s in m + "c":
            h = activate(
                [
                    z + w[220 + i * 3 + "abc".index(s)]
                    for i, z in enumerate(affine(w, 232, 204, h, 4))
                ]
            )
        return affine(w, 0, 176, h, 4)

    @lru_cache(None)
    def intent(i, x, g):
        w = weights[i]
        z = activate(affine(w, 16, 0, xy(x) + xy(g), 4))
        return tuple(sum(w[176 + 4 * r + c] * z[r] for r in range(4)) for c in range(4))

    def choice(w, h, z):
        return affine(w, 128, 108, [a * (1 + b) for a, b in zip(h, z)], 5)

    @lru_cache(None)
    def eos(i, x, g):
        w = weights[i]
        q = choice(w, activate(affine(w, 28, 20, xy(x), 4)), intent(i, x, g))
        return softmax(affine(w, 148, 133, [a - mean(q) for a in q], 3))[2]

    @lru_cache(50000)
    def response(j, x, m, a, path, y):
        w = weights[j]
        z = encode(j, m)
        h = activate(affine(w, 28, 20, xy(x), 4))
        out = []
        for n in range(len(a) + int(y is not None)):
            p = softmax(choice(w, h, z))
            action = 4 if n == len(a) else int(a[n])
            out.append((action, p[action], p[4]))
            if action == 4:
                break
            v = affine(w, 104, 64, h, 4)
            u = affine(w, None, 80, xy(path[n]), 4)
            h = activate([v[i] + u[i] + w[88 + 4 * i + action] for i in range(4)])
        return out

    counts = defaultdict(Counter)
    for (i, j, x, g, k), (turns, t, r, s) in data.items():
        if x == g:
            continue
        c = counts[i, j, s]
        c["n"] += 1
        c["reward"] += 0.99**t if s else -1
        for p, m, a, path, y in turns:
            if m is None:
                if r == 0:
                    c["ended"] += 1
                    c["p_end"] += eos(i, p, g)
                continue
            if p == g:
                c["continued"] += 1
                c["ignored_end"] += eos(i, p, g)
            for action, prob, stop in response(j, p, m, a, path, y):
                c["decisions"] += 1
                c["score_l1"] += 2 * (1 - prob)
                if action != 4:
                    c["moves"] += 1
                    c["stop_mass"] += stop
                    c["certain"] += prob > 0.999
                    c["move" + str(action)] += 1
            if y is None:
                c["unfinished"] += 1
    rows = []
    for (i, j, s), c in sorted(counts.items()):
        rows.append(
            dict(
                id=id,
                step=step,
                i=i,
                j=j,
                ok=s,
                n=c["n"],
                reward=c["reward"] / c["n"],
                ended=c["ended"],
                p_end=c["p_end"] / max(1, c["ended"]),
                continued=c["continued"],
                p_end_continued=c["ignored_end"] / max(1, c["continued"]),
                moves=c["moves"],
                up=c["move0"],
                down=c["move1"],
                left=c["move2"],
                right=c["move3"],
                unfinished=c["unfinished"],
                certain=c["certain"],
                avg_stop_before_move=c["stop_mass"] / max(1, c["moves"]),
                mean_action_score_l1=c["score_l1"] / max(1, c["decisions"]),
            )
        )
    dump(base / f"{step}.signal.csv", rows)


if __name__ == "__main__":
    signal(*map(int, sys.argv[1:]))
