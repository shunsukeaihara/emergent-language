"""Aggregate complete C++ runs using only the Python standard library."""

import csv
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

RAW = Path("raw")
MODELS = ("D", "S", "C")
SEEDS = range(30)
METRICS = ("normal", "self", "back")


def save(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(x, 9) if isinstance(x, float) else x for k, x in row.items()})


def replay(x, actions):
    repeats = 0
    for a in actions:
        assert a in "0123"
        mask = 2 if a in "01" else 1
        y = x | mask if a in "13" else x & ~mask
        repeats += y == x
        x = y
    return x, repeats


def training(name):
    count = wins = long_runs = longest = 0
    halves = [0, 0]
    with open(RAW / f"{name}-train.csv") as f:
        next(f)
        for line in f:
            t, role, x, g, m, a, n, b, y, loss = line.split(",")
            assert bool(n) == (name[1] == "2")
            count += 1
            wins += g == y
            halves[count > 49600] += g == y
            longest = max(longest, len(a), len(b))
            long_runs += (len(a) >= 72) + (len(b) >= 72)
    assert count == 99200 and t == "3100"
    return dict(train=wins/count, early=halves[0]/49600, late=halves[1]/49600,
                long_train=long_runs, max_train=longest)


def summarize(job):
    condition, seed = job
    rounds = int(condition[1])
    name = f"{condition}-{seed}"
    assert (RAW / f"{name}.log").read_text().endswith("complete\n")
    result = dict(condition=condition, seed=seed, **training(name))
    groups = defaultdict(Counter)
    interventions = defaultdict(Counter)
    lengths = []
    baseline = Counter()
    tasks = Counter()
    with open(RAW / f"{name}-eval.csv") as f:
        for r in csv.DictReader(f):
            x, g, y = int(r["x"]), int(r["g"]), int(r["end"])
            phase = int(r["phase"])
            tasks[phase, r["role"], x, g] += 1
            mid, ra = replay(x, r["a1"])
            final, rb = replay(mid, r["a2"])
            assert final == y
            w = len(r["a1"]) + len(r["a2"])
            d = (x ^ g).bit_count()
            ok = y == g
            values = dict(normal=ok, self=int(r["self"]) == g, back=int(r["back"]) == g,
                          echo=r["relay"] == r["m1"], writes=w, rewrites=ra + rb,
                          stops=(not r["a1"]) + (rounds == 2 and not r["a2"]),
                          first=mid == g, lost=mid == g and not ok, excess=(w-d)*ok)
            if not phase:
                baseline.update(values)
                continue
            lengths.append(w)
            for key in ("all", "role"+r["role"], "d"+str(d)):
                groups[key].update(values, count=1)
            for turn in range(1, rounds+1):
                cf = "cf"+str(turn)
                m, a = "m"+str(turn), "a"+str(turn)
                alt = r[cf+m]
                kind = "same" if alt == r[m] else "equal" if len(alt)==len(r[m]) else "other"
                z, _ = replay(x, r[cf+"a1"] + r[cf+"a2"])
                assert z == int(r[cf+"end"])
                if turn == 2:
                    assert r["a1"] == r[cf+"a1"] and r["m1"] == r[cf+"m1"]
                if kind == "same":
                    assert r[a] == r[cf+a] and z == y and float(r[cf+"tv"]) == 0
                for k in ("all", kind):
                    interventions[turn, k].update(count=1, changed=r[a] != r[cf+a],
                        tv=float(r[cf+"tv"]), drop=ok - (z == g))
    assert len(tasks)==64 and set(tasks.values())=={160}
    for k in METRICS:
        result["pre_"+k] = baseline[k]/5120
        result[k] = groups["all"][k]/5120
        result["gain_"+k] = result[k]-result["pre_"+k]
    result["use"] = int(result["normal"] > max(0.25, result["pre_normal"]))
    result["joint"] = int(all(result[k] > max(0.25, result["pre_"+k]) for k in METRICS))
    result["p95"] = sorted(lengths)[math.ceil(len(lengths)*0.95)-1]
    result["max"] = max(lengths)
    for key, c in groups.items():
        prefix = "" if key=="all" else key+"_"
        for k in ("normal", "self", "back", "writes", "rewrites", "echo", "first", "lost"):
            result[prefix+k] = c[k]/c["count"]
        result[prefix+"stop"] = c["stops"]/(c["count"]*rounds)
        result[prefix+"excess"] = c["excess"]/c["normal"] if c["normal"] else None
    for t in (1,2):
        for key in ("all", "same", "equal", "other"):
            c = interventions[t,key]
            prefix = f"t{t}_{key}_"
            result[prefix+"n"] = c["count"]
            for k in ("changed", "tv", "drop"):
                result[prefix+k] = c[k]/c["count"] if c["count"] else None
    return result


def report(rows):
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    grouped = {c: [r for r in rows if r["condition"]==c] for c in conditions}
    stats = []
    def entry(label, k, values):
        if None in values:
            return
        xs = sorted(values)
        stats.append(dict(condition=label, metric=k, median=median(xs), lo=xs[9], hi=xs[20]))

    for label, group in grouped.items():
        for k in list(rows[0])[2:]:
            entry(label, k, [r[k] for r in group])
        print(label, "use", sum(r["use"] for r in group), "joint", sum(r["joint"] for r in group),
              "medians", *(round(median(r[k] for r in group)*100, 3) for k in METRICS))
    contrasts = [(m+"2", m+"1") for m in MODELS]
    contrasts += [(b+n, a+n) for a,b in zip(MODELS, MODELS[1:]) for n in "12"]
    for b, a in contrasts:
        for k in (*METRICS, "writes"):
            entry(b+"-"+a, k, [u[k]-v[k] for u,v in zip(grouped[b],grouped[a])])
    compact = ("condition seed train early late long_train max_train pre_normal normal gain_normal "
               "pre_self self gain_self pre_back back gain_back use joint p95 max writes rewrites "
               "echo lost stop excess t1_all_drop t2_all_drop pre_bound bound").split()
    save("results.csv", [{k: r[k] for k in compact} for r in rows])
    save(RAW / "details.csv", rows)
    save(RAW / "summary.csv", stats)


if __name__ == "__main__":
    jobs = [(m+n,s) for m in MODELS for n in "12" for s in SEEDS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(summarize, jobs))
    with open(RAW / "bounds.csv") as f:
        for row, bound in zip(rows, csv.DictReader(f), strict=True):
            assert row["condition"] == bound["condition"] and row["seed"] == int(bound["seed"])
            for key in ("pre_bound", "bound"):
                row[key] = float(bound[key])
                assert 0.25 <= row[key] <= 1
    report(rows)
