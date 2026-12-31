"""Check and summarize the dialogue logs. No simulator is launched here."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

RAW = Path("raw")


def replay(x, actions):
    repeats = 0
    for a in actions:
        assert a in "0123"
        mask = 2 if a in "01" else 1
        y = x | mask if a in "13" else x & ~mask
        repeats += y == x
        x = y
    return x, repeats


def read_turns(path, count, totals=None):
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
    if set(trials) != set(range(count)):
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
    trials = read_turns(path, len(totals), totals)
    final = [modal_routes(trials, stop) for stop in (False, True)]
    for snapshot in sorted(path.parent.glob(path.stem+"-*.csv"), key=lambda f: int(f.stem.split("-")[-1])):
        sample = read_turns(snapshot, len(totals))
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


def evaluations(path, repeats):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 64 * repeats:
        raise ValueError(f"incomplete evaluation: {path}")
    for phase, label in enumerate(("before", "after")):
        data = [r for r in rows if int(r["phase"]) == phase]
        if len(data) != 32 * repeats or any(
                (int(r["role"]), int(r["x"]), int(r["g"])) != (i % 2, i // 8 % 4, i // 2 % 4)
                for i, r in enumerate(data)):
            raise ValueError(f"incomplete evaluation: {path} {label}")
        yield label, data


def summarize_dialogue(path, repeats):
    for label, data in evaluations(path, repeats):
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
    report_turns(trace, data)


def unique_mode(counts):
    modes = [state for state, n in counts.items() if n == max(counts.values())]
    return bits(modes[0]) if len(modes) == 1 else "同率"


def boundary_rows(settings, seed, repeats):
    name = f"{settings}_seed{seed}"
    _, (_, final) = evaluations(RAW / f"dialogue-{name}.csv", repeats)
    # Count the response immediately after the prefix, regardless of later turns.
    spontaneous = defaultdict(Counter)
    turns = RAW / f"turns-{name}.csv"
    trial = turn = 0
    first = None
    with turns.open() as f:
        for row in csv.DictReader(f):
            turn += 1
            if int(row["trial"]) != trial or int(row["turn"]) != turn or trial >= len(final):
                raise ValueError(f"incomplete turns: {name}")
            if row["message"] == "EOS":
                if turn != int(final[trial]["turns"]) + 1 or row["after"] != final[trial]["end"]:
                    raise ValueError(f"wrong terminal state: {name} {trial}")
                trial += 1
                turn = 0
                continue
            if row["initial"] != "3" or row["turn"] not in ("1", "2"):
                continue
            if row["turn"] == "1":
                first = row
                if row["message"] in ("aa", "bb"):
                    spontaneous[row["message"][0], "joined"][row["after"]] += 1
            elif first and first["trial"] == row["trial"] and first["message"] == row["message"] in ("a", "b"):
                spontaneous[row["message"], "split"][row["after"]] += 1

    with (RAW / f"boundaries-{name}.csv").open() as f:
        probes = list(csv.DictReader(f))
    if trial != len(final) or turn or len(probes) != 4 * repeats:
        raise ValueError(f"incomplete run: {name}")
    for symbol in ("a", "b"):
        row = dict(settings=settings, seed=seed, status="complete", symbol=symbol, trials=len(final),
                   successes=sum(r["end"] == r["g"] for r in final))
        responses = []
        for who in ("0", "1"):
            samples = [r for r in probes if r["symbol"] == symbol and r["listener"] == who]
            if sorted(int(r["repeat"]) for r in samples) != list(range(repeats)):
                raise ValueError(f"incomplete replay: {name} {symbol} {who}")
            modes = tuple(unique_mode(Counter(r[k] for r in samples))
                          for k in ("joined", "intermediate", "split"))
            responses.append(modes)
            row["listener_"+who] = f"{modes[0]} / {modes[1]}→{modes[2]}"
        row["both_different"] = int(all("同率" not in (j, s) and j != s for j, _, s in responses))
        row["both_original"] = int(all(route == ("00", "10", "01") for route in responses))
        for kind in ("joined", "split"):
            played = Counter(r[kind] for r in probes if r["symbol"] == symbol)
            for origin, counts in (("natural", spontaneous[symbol, kind]), ("replay", played)):
                for state in "0123":
                    row[f"{origin}_{kind}_{bits(state)}"] = counts[state]
        yield row


def complete(name):
    return all((RAW / f"{part}-{name}.csv").is_file() and
               not (RAW / f"{part}-{name}.csv.partial").exists()
               for part in ("dialogue", "turns", "boundaries"))


def report_boundaries(settings, seeds, repeats):
    rows = []
    for seed in seeds:
        if complete(f"{settings}_seed{seed}"):
            rows.extend(boundary_rows(settings, seed, repeats))
        else:
            rows.append(dict(settings=settings, seed=seed, status="incomplete"))
    finished = [r for r in rows if r.get("symbol") == "b"]
    print(settings, "completed", len(finished), "of", len(seeds),
          "missing or incomplete", [r["seed"] for r in rows if r["status"] != "complete"])
    if not finished:
        raise ValueError("no completed runs")
    path = RAW / f"boundary-summary-{settings}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(finished[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    hits = [r["successes"] for r in finished]
    print("successes", sum(hits), "/", len(hits)*32*repeats, "median", median(hits),
          "min", min(hits), "max", max(hits))
    for c in "ba":
        extra = [r for r in rows if r.get("symbol") == c and r["seed"] != 0]
        print(c, len(extra), "new populations")
        for key in ("both_different", "both_original"):
            print(key, [r["seed"] for r in extra if r[key]])


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, default=0, help="inspect the full dialogue for one seed")
    mode.add_argument("--boundaries", type=int, nargs="+", metavar="SEED",
                      help="compare joined and split utterances for these seeds")
    args = parser.parse_args()
    seeds = args.boundaries or [args.seed]
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error("use distinct nonnegative seeds")
    groups = set()
    for path in RAW.glob("dialogue-grounded*_seed*.csv"):
        settings, seed = path.stem.removeprefix("dialogue-").rsplit("_seed", 1)
        if int(seed) in seeds and complete(f"{settings}_seed{seed}"):
            groups.add(settings)
    if not groups:
        parser.error("no complete dialogue logs for these seeds")
    for settings in sorted(groups):
        repeats = int(settings.rsplit("_repeats", 1)[1])
        if args.boundaries:
            report_boundaries(settings, seeds, repeats)
        else:
            summarize_dialogue(RAW / f"dialogue-{settings}_seed{args.seed}.csv", repeats)


if __name__ == "__main__":
    main()
