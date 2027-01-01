"""Paired comparisons only when every required population passed confirmation."""

from pathlib import Path
import csv, json
from collections import defaultdict
from statistics import mean, median, stdev
from itertools import product
from diagnose import dump


def comparisons(root):
    runs = list(csv.DictReader((root / "ledger.csv").open()))
    outcomes = {z["id"]: z for z in csv.DictReader((root / "outcomes.csv").open())}
    index = {}
    for row in runs:
        if row["phase"] in ("initial", "direction", "validation"):
            m = 1 + int(row["motor"]) // 2 + 2 * int(row["speech"])
            index[int(row["seed"]), int(row["pg"]), int(row["w"]), m] = row["id"]
    seeds = sorted({k[0] for k in index})
    raw = []
    summary = []
    coverage = []
    by = defaultdict(list)

    def match(seed, label, keys, weights=(1, -1)):
        ids = [index.get((seed, *key)) for key in keys]
        if not all(ids):
            return
        paired = all(i in outcomes for i in ids)
        for k in [
            "all_C",
            "all_P",
            "contrast",
            "near_D",
            "L",
            "near_J",
            "E",
            "T",
            "ops",
            "words",
            "symbols",
        ]:
            if paired and all(outcomes[i][k] for i in ids):
                values = [float(outcomes[i][k]) for i in ids]
                value = sum(a * b for a, b in zip(values, weights))
            else:
                value = None
            name = ("validation" if seed >= 1701 else "explore", label, k)
            by[name].append(value)
            raw.append(
                dict(
                    stage=name[0],
                    comparison=label,
                    metric=k,
                    seed=seed,
                    ids="/".join(ids),
                    difference=value,
                )
            )
        if paired:
            ls = [
                json.loads((root / i / "analyze/listeners.json").read_text())
                for i in ids
            ]
            common = set.intersection(*(set(x) for x in ls))
            for i, x in zip(ids, ls):
                coverage.append(
                    dict(
                        seed=seed,
                        comparison=label,
                        id=i,
                        keys=len(x),
                        common=len(common),
                        matched_L=(
                            mean(x[c] for c in sorted(common)) if common else None
                        ),
                    )
                )

    for seed in seeds:
        for w in range(1, 5):
            for m in range(1, 5):
                for pg in (0, 1):
                    match(
                        seed,
                        f"W{w} M{m} PG2-PG{pg}",
                        [(2, w, m), (pg, w if not pg else 0, m)],
                    )
        for pg, w in {(p, w) for s, p, w, m in index if s == seed}:
            for m in (2, 3, 4):
                match(seed, f"PG{pg} W{w} M{m}-M1", [(pg, w, m), (pg, w, 1)])
            match(
                seed,
                f"PG{pg} W{w} interaction",
                [(pg, w, m) for m in (4, 2, 3, 1)],
                (1, -1, -1, 1),
            )
    for (stage, label, k), v in sorted(by.items()):
        x = [a for a in v if a is not None]
        n = len(x)
        pos = sum(a > 0 for a in x)
        neg = sum(a < 0 for a in x)
        summary.append(
            dict(
                stage=stage,
                comparison=label,
                metric=k,
                planned=len(v),
                n=n,
                positive=pos,
                zero=n - pos - neg,
                negative=neg,
                mean=mean(x) if n else None,
                median=median(x) if n else None,
                minimum=min(x, default=None),
                maximum=max(x, default=None),
                se=stdev(x) / n**0.5 if n > 1 else None,
                candidate=stage == "validation"
                and k not in ("T", "words", "ops", "symbols")
                and n >= 6
                and pos * 4 >= 3 * n
                and median(x) >= 0.05,
            )
        )
    dump(root / "differences.csv", raw)
    dump(root / "paired.csv", summary)
    if coverage:
        dump(root / "matched.csv", coverage)


if __name__ == "__main__":
    comparisons(Path("raw"))
