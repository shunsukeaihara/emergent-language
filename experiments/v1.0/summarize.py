"""Aggregate complete C++ runs using only the Python standard library."""

import argparse
import csv
import subprocess
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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


def report_transfer(rows):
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
    save(RAW / "details.csv", rows)
    save(RAW / "summary.csv", stats)


    return [{k: round(r[k], 9) if isinstance(r[k], float) else r[k] for k in compact}
            for r in rows]


def transfer_rows():
    jobs = [(m+n,s) for m in MODELS for n in "12" for s in SEEDS]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(summarize, jobs))
    with open(RAW / "bounds.csv") as f:
        for row, bound in zip(rows, csv.DictReader(f), strict=True):
            assert row["condition"] == bound["condition"] and row["seed"] == int(bound["seed"])
            for key in ("pre_bound", "bound"):
                row[key] = float(bound[key])
                assert 0.25 <= row[key] <= 1
    return report_transfer(rows)


def grounded_row(condition, seed):
    phases = defaultdict(Counter)
    tasks = Counter()
    hits = Counter()
    words = defaultdict(set)
    with open(RAW/f"{condition}{seed}.csv") as f:
        for r in csv.DictReader(f):
            phase, g = r["phase"], r["g"]
            c = phases[phase]
            c.update({k: int(r[k]==g) for k in ("guess","end","self","back")})
            c["n"] += 1
            if phase=="1":
                key = (r["role"],r["x"],g)
                tasks[key] += 1
                hits[key] += r["end"]==g
            if phase=="2":
                words[r["role"],r["x"]].add(r["msg"])
    assert len(tasks)==32 and set(tasks.values())=={160}
    assert [phases[p]["n"] for p in "012"] == [5120,5120,32]
    row = dict(condition=condition, seed=seed, errors=5120-phases["1"]["end"],
               worst=min(hits.values())/160, words=sum(map(len,words.values()))/8)
    for p,prefix in zip("012",("pre_","","greedy_")):
        c=phases[p]
        for k in ("guess","end","self","back"):
            row[prefix+k]=c[k]/c["n"]
    for prefix in ("pre_", "", "greedy_"):
        row[prefix+"normal"] = row.pop(prefix+"end")
    row["gain_normal"] = row["normal"] - row["pre_normal"]
    return row

def interval(values):
    xs = sorted(values)
    return [round(v*100, 4) for v in (xs[0], xs[9], median(xs), xs[20], xs[-1])]


def describe(label, rows):
    print(label, "errors", sum(r["errors"] for r in rows),
          "perfect", sum(r["errors"] == 0 for r in rows),
          "greedy perfect", sum(r["greedy_normal"] == 1 for r in rows))
    for key in ("pre_normal", "normal", "gain_normal", "worst", "guess", "self", "back",
                "greedy_normal", "greedy_back"):
        print(key, interval(r[key] for r in rows))
    print("words", median(r["words"] for r in rows))


def grounded_rows(confirm):
    groups = {c: [grounded_row(c, s) for s in SEEDS] for c in "PNFGHJ"}
    for label, rows in groups.items():
        describe(label, rows)
    for a, b in ("NP", "GF", "FP", "GN", "HG", "JG"):
        print(a+"-"+b, interval(r["normal"]-q["normal"]
                                for r, q in zip(groups[a], groups[b], strict=True)))

    # Select on seeds 0–29 only. Summarizing saved results never launches training.
    chosen = max("GHJ", key=lambda c: (min(r["normal"] for r in groups[c]),
                                       sum(r["normal"] for r in groups[c])))
    seeds = range(30, 60)
    if confirm:
        def launch(seed):
            subprocess.run(["./build/experiment", "--legacy", chosen, str(seed)], check=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(launch, seeds))
    held_out = [grounded_row(chosen, s) for s in seeds]
    describe(chosen+" confirmation", held_out)
    return [r for group in groups.values() for r in group] + held_out


def read_turns(path, totals=None):
    """Check each observed write and the final silence against the trial log."""
    trials = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            trial = int(r["trial"])
            rows = trials[trial]
            before = rows[-1]["after"] if rows else r["initial"]
            if (int(r["turn"]) != len(rows)+1 or r["before"] != before or
                    (rows and rows[-1]["message"] == "EOS") or
                    (int(r["role"]), int(r["initial"]), int(r["goal"])) !=
                    (trial % 2, trial // 8 % 4, trial // 2 % 4)):
                raise ValueError(f"{path}: broken sequence at {trial}")
            if r["message"] == "EOS" and (r["guess"] or r["writes"]):
                raise ValueError(f"{path}: action after silence at {trial}")
            if replay(int(before), r["writes"])[0] != int(r["after"]):
                raise ValueError(f"{path}: write mismatch at {trial}")
            rows.append(r)
    if set(trials) != set(range(32*160)):
        raise ValueError(f"{path}: missing trials")
    for trial, rows in trials.items():
        if rows[-1]["message"] != "EOS":
            raise ValueError(f"{path}: missing EOS at {trial}")
        if totals is not None:
            lengths = [len(r["message"]) for r in rows[:-1]]
            expected = [int(totals[trial][k]) for k in ("first", "end", "turns", "symbols", "longest")]
            if expected != [int(rows[0]["after"]), int(rows[-1]["after"]), len(lengths),
                            sum(lengths), max(lengths, default=0)]:
                raise ValueError(f"{path}: evaluation mismatch at {trial}")
    return trials


def route(rows, until_goal=False):
    path = []
    for r in rows[:-1]:
        if until_goal and r["before"] == r["goal"]:
            break
        path.append((r["message"], r["after"]))
    return tuple(path)


def modal_routes(trials, until_goal=False):
    counts = defaultdict(Counter)
    for rows in trials.values():
        r = rows[0]
        counts[r["initial"], r["goal"], r["role"]][route(rows, until_goal)] += 1
    return {k: {path for path, n in c.items() if n == max(c.values())} for k, c in counts.items()}


def bits(value):
    return format(int(value), "02b")


def describe_turn(r):
    if r["message"] == "EOS":
        return "EOS"
    actions = "→".join(("左0", "左1", "右0", "右1")[int(a)] for a in r["writes"])
    return f'{r["message"]}（推定{bits(r["guess"])}、{actions or "書き込みなし"}）→{bits(r["after"])}'


def report_turns(path, totals):
    trials = read_turns(path, totals)
    final = [modal_routes(trials, stop) for stop in (False, True)]
    for snapshot in sorted(path.parent.glob(path.stem+"-*.csv")):
        sample = read_turns(snapshot)
        changes = []
        for stop, ref in zip((False, True), final):
            modes = modal_routes(sample, stop)
            changes.append(sum(modes[k] != ref[k] for k in ref))
        print(snapshot.stem, "different modes (full, to goal)", *changes,
              "longest conversation", max(len(t)-1 for t in sample.values()))

    groups = defaultdict(list)
    retries = Counter()
    detail = path.with_name(path.name.replace("turns-", "observations-"))
    with detail.open("w", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["試行ID", "指示者→行動者", "初期", "目標", "初回後", "最終", "発話数", "対話と操作"])
        for trial, rows in trials.items():
            first = rows[0]
            x, g = first["initial"], first["goal"]
            groups[x, g].append(rows)
            if len(rows) > 2 and first["after"] != g:
                retries[first["after"] != x, first["message"] != rows[1]["message"],
                        rows[1]["after"] == g, first["after"]] += 1
            writer.writerow([trial, ("甲→乙", "乙→甲")[int(first["role"])],
                             *map(bits, (x, g, first["after"], rows[-1]["after"])),
                             len(rows)-1, " ／ ".join(map(describe_turn, rows))])
    for (x, g), group in sorted(groups.items()):
        path_mode, n = Counter(map(route, group)).most_common(1)[0]
        print(bits(x), bits(g), "first", sum(t[0]["after"] == g for t in group),
              "final", sum(t[-1]["after"] == g for t in group), "modal", n,
              " / ".join(m+"→"+bits(y) for m, y in path_mode) or "EOS")
    print("retries", sum(retries.values()),
          "same message", sum(n for (_, changed, _, _), n in retries.items() if not changed),
          "reached on second", sum(n for (_, _, reached, _), n in retries.items() if reached))
    for (moved, changed, reached, state), count in retries.most_common():
        print(bits(state), "moved" if moved else "unchanged", "new" if changed else "same",
              "reached" if reached else "missed", count)
    print("failed trials", [i for i, t in trials.items() if t[-1]["after"] != t[0]["goal"]])


def summarize_dialogue(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for phase, label in enumerate(("before", "after")):
        data = [r for r in rows if int(r["phase"]) == phase]
        counts = Counter((r["role"], r["x"], r["g"]) for r in data)
        if len(counts) != 32 or set(counts.values()) != {160}:
            raise ValueError(f"incomplete evaluation: {path} {label}")
        print(path.stem, label, len(data), "trials")
        for match in (True, False):
            tasks = [r for r in data if (r["x"] == r["g"]) == match]
            stop = sum(float(r["stop_probability"]) for r in tasks) / len(tasks)
            silent = sum(int(r["turns"]) == 0 for r in tasks)
            print("initial match", match, "silence", f"{silent}/{len(tasks)}",
                  "mean stop probability", f"{stop:.4%}")
        turns = [int(r["turns"]) for r in data]
        print("first", sum(r["first"] == r["g"] for r in data),
              "final", sum(r["end"] == r["g"] for r in data),
              "multiple", sum(t > 1 for t in turns),
              "max turns", max(turns), "max length", max(int(r["longest"]) for r in data))


    trace = path.with_name(path.name.replace("dialogue-", "turns-"))
    if trace.exists():
        report_turns(trace, [r for r in rows if r["phase"] == "1"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true",
                        help="run the selected condition on seeds 30–59 before summarizing")
    parser.add_argument("--legacy", action="store_true", help="aggregate archived fixed protocols")
    args = parser.parse_args()
    if not (args.legacy or args.confirm):
        files = sorted(RAW.glob("dialogue-*.csv"))
        if not files:
            parser.error("no completed dialogue data; run make run first")
        for path in files:
            summarize_dialogue(path)
        return
    rows = grounded_rows(args.confirm)
    rows = transfer_rows() + rows
    fields = dict.fromkeys(["condition", "seed", "normal", "self", "back"])
    for row in rows:
        fields.update(dict.fromkeys(row))
    with open("results.csv", "w") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
