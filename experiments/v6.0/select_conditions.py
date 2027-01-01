"""Apply the preregistered selection order only to reviewed, complete runs."""

import csv, sys
from pathlib import Path
from itertools import product
from statistics import mean


def selection(base, mode):
    rows = list(csv.DictReader((base / "ledger.csv").open()))
    outcomes = {r["id"]: r for r in csv.DictReader((base / "outcomes.csv").open())}
    by = {}
    for row in rows:
        if row["phase"] in ("control", "validation"):
            continue
        key = tuple(int(row[k]) for k in ["seed", "pg", "w", "r", "n"]) + (
            1 + int(row["motor"]) // 2 + 2 * int(row["speech"]),
        )
        assert key not in by
        by[key] = row

    def score(seed, pg, local, m):
        r = by[seed, pg, *local, m]
        if r["state"] in ("plateau", "unstable", "unconfirmed"):
            return None
        if r["state"] != "reached":
            raise ValueError("Unresolved run " + r["id"])
        v = outcomes[r["id"]]
        return float(v["near_J"]), float(v["E"])

    def order(values, local):
        return (-len(values), *(-mean(x) for x in zip(*values)), *local)

    candidates = set()
    for w, pg in product(range(1, 5), [0, 2]):
        options = []
        for r, n in product(range(1, 7), [1, 2]):
            local = w, r, n
            values = [
                v for m in range(1, 5) if (v := score(1601, pg, local, m)) is not None
            ]
            if values:
                options.append(order(values, local))
        candidates.add(min(options)[-3:] if options else (w, 5, 2))
    if mode == "repeat":
        return [c for c in sorted(candidates) if c[1:] != (5, 2)]
    assert mode == "validation"
    ranking = []
    for local in candidates:
        paired = []
        successes = 0
        eligible = True
        for seed, m in product([1601, 1602], range(1, 5)):
            baseline = score(seed, 1, (0, 0, 0), m)
            pg2 = score(seed, 2, local, m)
            successes += int(pg2 is not None) + int(
                score(seed, 0, local, m) is not None
            )
            if baseline and pg2:
                paired.append(tuple(a - b for a, b in zip(pg2, baseline)))
            elif m == 4:
                eligible = False
        if eligible:
            ranking.append((-successes, *order(paired, local)))
    return [min(ranking)[-3:]] if ranking else []


if __name__ == "__main__":
    for c in selection(Path("raw"), sys.argv[1]):
        print(*c)
