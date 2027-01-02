"""Validate stored checkpoints and replay every observation without running the learner."""

from collections import Counter
from pathlib import Path
from statistics import mean
import gzip, sys, math
from itertools import product


def replay(line, people=None):
    left, right = line.split(" | ")
    i, j, x, g, k, *tokens = left.split()
    i, j, x, g, k = map(int, (i, j, x, g, k))
    key = i, j, x, g, k
    assert (
        ((people is None and 0 <= i < 3 and j == (i + 1 + k % 2) % 3 and 0 <= k < 10)
         or (people is not None and 0 <= i < people and 0 <= j < people and i != j and 0 <= k < 5))
        and 0 <= x < 16
        and 0 <= g < 16
    )
    time = 0
    turns = []
    reason = None
    for token in tokens:
        assert reason is None
        start = x
        m, _, response = token.partition(":")
        assert len(m) <= 17 and set(m[:-1]) <= set("01") and m[-1] in "012"
        time += len(m) - 1
        assert time <= 128
        if not response:
            if m == "2":
                reason = 0
            else:
                assert m[-1] != "2" and (len(m) == 17 or time == 128)
                reason = 1 if len(m) == 17 else 2
            turns.append((x, None, None, (), None))
            continue
        assert m[-1] == "2" and len(m) > 1
        actions, _, stop = response.partition(";")
        a, *path = actions.split(",")
        assert (
            len(a) == len(path) + 1 and set(a[:-1]) <= set("0123") and a[-1] in "01234"
        )
        for move, y in zip(a, path):
            u, v = divmod(x, 4)
            x = (
                max(0, x - 4) if u else x,
                x + 4 if u < 3 else x,
                x - 1 if v else x,
                x + 1 if v < 3 else x,
            )[int(move)]
            assert x == int(y)
            time += 1
        assert time <= 128
        if stop:
            assert a[-1] == "4" and stop == f"{x},{time}"
        else:
            assert a[-1] != "4" and time == 128
            reason = 3
        turns.append(
            (
                start,
                m[:-1].translate(str.maketrans("01", "ab")),
                a[:-1],
                tuple(map(int, path)),
                x if stop else None,
            )
        )
    t, r, s, reward = right.split()
    ok = int(reason == 0 and x == g)
    assert (time, reason, ok) == tuple(map(int, (t, r, s))) and math.isclose(
        float(reward), 0.99**time if ok else -1, abs_tol=1e-14
    )
    return key, turns, time, reason, ok


def config(root, id, smoke=False):
    row = (root / "plan").read_text().splitlines()[id - 1].split()[1:]
    if smoke:
        row[0] = "1799" if len(row) == 15 else "1599"
    return "association-v1 " + " ".join(row)


def read(root, id, label, end, bank, full=False, smoke=False):
    base = root / str(id)
    lines = (base / f"{label}.txt").read_text().splitlines()
    assert lines[0] == f"{config(root,id,smoke)} {end} {bank}" and lines[-1].startswith(
        "done "
    )
    if lines[1].startswith("train"):
        assert (base / f"{label}.bin").stat().st_size == len(
            lines[0].rsplit(" ", 1)[0]
        ) + 1 + 3 * 284 * 8
        assert sum(
            int(t.split()[-1])
            for t in (base / f"{label}.heard").read_text().splitlines()
        ) == int(lines[1].split()[2])
    ev = {}
    for l in lines[1:-1]:
        name, *nums = l.split()
        assert all(math.isfinite(float(x)) for x in nums)
        if name == "eval":
            i, j, a, *counts = map(int, nums)
            assert (
                len(counts) == 8
                and sum(counts) == (80 if a else 1200)
                and (i, j, a) not in ev
            )
            ev[i, j, a] = counts
    assert len(ev) == 12 * bool(bank)
    data = {}
    if full:
        counts = Counter()
        with gzip.open(base / f"{label}.trace.gz", "rt") as f:
            assert next(f).strip() == lines[0]
            for l in f:
                key, turns, t, r, s = replay(l)
                i, j, x, g, k = key
                assert key not in data
                data[key] = turns, t, r, s
                counts[i, j, int(x == g), 2 * r + s] += 1
        assert len(data) == 7680
        for key, v in ev.items():
            assert v == [counts[key + (n,)] for n in range(8)]
    return [ev[key][1] for key in sorted(ev) if not key[2]], data


def stable(hist):
    h = hist[-3:]
    return len(h) == 3 and min(map(sum, h)) >= 7128 and min(map(sum, zip(*h))) >= 3528


def flat(hist):
    if len(hist) < 8:
        return False
    return all(
        mean(f(v) for v in hist[-4:]) - mean(f(v) for v in hist[-8:-4]) < limit
        for f, limit in [(sum, 36), (min, 6)]
    )


def status(root, id):
    base = root / str(id)
    steps = sorted(int(p.stem) for p in base.glob("[0-9]*.txt"))
    hist = []
    step = 0
    for n, step in enumerate(steps, 1):
        assert step == n * 5000 and not stable(hist)
        hist.append(read(root, id, step, step, n if n < 2046 else n + 2)[0])
    if stable(hist):
        if not (base / "confirm.txt").exists():
            return "confirm", step, 2046
        c = read(root, id, "confirm", step, 2046)[0]
        if sum(c) < 7128 or min(c) < 1176:
            return "unconfirmed", step, 2046
        if not (base / "analyze.txt").exists():
            return "analyze", step, 2047
        read(root, id, "analyze", step, 2047)
        return "reached", step, 2047
    if flat(hist) and not (base / f"{step}.continue").exists():
        return "inspect", step, len(hist)
    return "train", step, len(hist) + 1 + (2 if len(hist) >= 2045 else 0)


def smoke(root):
    rows = [l.split() for l in (root / "plan").read_text().splitlines()]
    assert len(rows) == len({tuple(r[1:]) for r in rows}) == 480
    main = [r for r in rows if r[1] == "1601" and r[0] != "control"]
    assert len(main) == 388 and len({tuple(r[2:6]) for r in main}) == 97
    for id, row in enumerate(rows, 1):
        if row[1] != "1601":
            continue
        if row[0] != "control":
            read(root, id, "one", 1, 0, False, True)
        if row[0] in ("initial", "control"):
            read(root, id, 32, 32, 1, True, True)
            updates = list(
                map(
                    float,
                    (root / str(id) / "32.txt").read_text().splitlines()[1].split()[3:],
                )
            )
            pg, solo, d, s = map(int, [row[2], row[8], row[9], row[10]])
            assert [u > 0 for u in updates] == [
                True,
                pg != 1,
                d >= 2,
                bool(s),
                bool(solo),
                bool(d % 2),
            ]
    assert stable([[1188] * 6] * 3) and not stable([[1175] + [1200] * 5] * 3)
    print("388 configurations and 32 complete banks OK")


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "smoke":
        smoke(root)
    else:
        print(*status(root, int(sys.argv[3])))
