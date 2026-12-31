"""Validate saved evaluations and compare the partner with the speaker's own response."""

import argparse
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
from statistics import mean, median, stdev

RAW = Path("raw")
csv.field_size_limit(sys.maxsize)


def replay(x, actions):
    for a in actions:
        if a not in "0123":
            raise ValueError("unknown action")
        mask = 2 if a in "01" else 1
        x = x | mask if a in "13" else x & ~mask
    return x


def bits(value):
    return format(int(value), "02b")


def describe_turn(r):
    if r["message"] == "EOS":
        return "EOS"
    actions = "→".join(("左0", "左1", "右0", "右1")[int(a)] for a in r["writes"])
    return f'{r["message"]}（{actions or "書き込みなし"}）→{bits(r["after"])}'


def read_turns(path, count):
    """Replay both action streams from the state at the time of each message."""
    expected = 0
    with path.open() as f:
        for trial, rows in groupby(csv.DictReader(f), key=lambda r: int(r["trial"])):
            if trial != expected or trial >= count:
                raise ValueError(f"{path}: unexpected trial {trial}")
            expected += 1
            x = trial // 8 % 4
            sequence = []
            for turn, r in enumerate(rows, 1):
                if (int(r["turn"]) != turn or int(r["before"]) != x or
                        (sequence and sequence[-1]["message"] == "EOS") or
                        (int(r["role"]), int(r["initial"]), int(r["goal"])) !=
                        (trial % 2, trial // 8 % 4, trial // 2 % 4)):
                    raise ValueError(f"{path}: broken sequence at {trial}")
                if r["message"] == "EOS":
                    if r["writes"] or r["self_writes"] or r["self_after"]:
                        raise ValueError(f"{path}: action after silence at {trial}")
                elif (not r["message"] or set(r["message"]) - set("ab") or
                      replay(x, r["self_writes"]) != int(r["self_after"])):
                    raise ValueError(f"{path}: incorrect self replay at {trial}")
                x = replay(x, r["writes"])
                if x != int(r["after"]):
                    raise ValueError(f"{path}: write mismatch at {trial}")
                sequence.append(r)
            if sequence[-1]["message"] != "EOS":
                raise ValueError(f"{path}: missing EOS at {trial}")
            yield sequence
    if expected != count:
        raise ValueError(f"{path}: missing trials")


def expected_matches(groups, left, right):
    # Expected matches after a random permutation of the responses within a group.
    matches = 0.0
    for group in groups.values():
        a, b = group[left], group[right]
        matches += sum(a[k] * b[k] for k in a) / a.total()
    return matches


def discount(name):
    field = re.search(r"_gamma([^_]+)_", name)
    return float(field[1]) if field else 1.0


def failure_reward(name):
    field = re.search(r"_failure([^_]+)_", name)
    return float(field[1]) if field else 0.0


def inspect(name, checkpoint, detail):
    suffix = f"{name}_at{checkpoint['pass']}.csv"
    gamma, failure = discount(name), failure_reward(name)
    silences = Counter()
    groups = defaultdict(lambda: defaultdict(Counter))
    outcomes, actions = defaultdict(Counter), defaultdict(Counter)
    routes = defaultdict(Counter)
    stats = dict.fromkeys((
        "first success silent turns symbols max_turns max_length wrong_silence writes "
        "no_write unchanged unchanged_unmet repeated at_goal left_goal lost "
        "probes partner_hits self_hits agreement action_agreement "
        "steps reward_sum mismatch mismatch_success mismatch_success_steps"
    ).split(), 0)
    detail_path = RAW / f"observations-{suffix}"
    stream = detail_path.open("w", encoding="utf-8-sig") if detail else nullcontext()
    solo = RAW / ("self-" + re.sub(r"_from[0-9]+_", "_", name) + ".csv")
    paired = "_from" in name and solo.exists() and not solo.with_suffix(".csv.partial").exists()
    if paired:
        stats.update(self_success=0, self_mismatch_success=0, self_mismatch_turns=0, self_max_turns=0)
    if "_from" in name:
        stats["mismatch_turns"] = 0
    with (RAW / f"dialogue-{suffix}").open() as f, stream as output, (
            solo.open() if paired else nullcontext()) as own:
        self_rows = csv.DictReader(own) if own else None
        if detail:
            writer = csv.writer(output)
            writer.writerow(["試行ID", "指示者→行動者", "初期", "目標", "初回後", "最終", "発話数",
                             "対話と操作", "自分で聞いた各発話の結果", "時間", "報酬"])
        trials = read_turns(RAW / f"turns-{suffix}", checkpoint["trials"])
        for i, (row, sequence) in enumerate(zip(csv.DictReader(f), trials, strict=True)):
            first, end = sequence[0], sequence[-1]["after"]
            role, initial, goal = first["role"], first["initial"], first["goal"]
            turns = sequence[:-1]
            lengths = [len(r["message"]) for r in turns]
            expected = [role, initial, goal, first["after"], end, str(len(turns)),
                        str(sum(lengths)), str(max(lengths, default=0))]
            if [row[k] for k in ("role", "x", "g", "first", "end", "turns", "symbols", "longest")] != expected:
                raise ValueError(f"{suffix}: evaluation mismatch at {i}")
            # Independent of the simulator's clock. The self replay is off the clock.
            steps = sum(lengths) + sum(len(r["writes"]) for r in turns)
            reward = gamma ** steps if end == goal else failure
            if "_gamma" in name and (int(row["steps"]) != steps or
                                     not math.isclose(float(row["reward"]), reward, rel_tol=1e-13)):
                raise ValueError(f"{suffix}: clock or reward mismatch at {i}")
            stats["steps"] += steps
            stats["reward_sum"] += reward
            if "mismatch_turns" in stats and initial != goal:
                stats["mismatch_turns"] += len(turns)
            if paired:
                row = next(self_rows, None)
                expected = [role, initial, goal, first["self_after"] if turns else initial]
                if not row or [row[k] for k in ("role", "x", "g", "first")] != expected:
                    raise ValueError(f"{solo}: unmatched first response at {i}")
                n, duration = int(row["turns"]), int(row["steps"])
                hit = row["end"] == goal
                if (n < 0 or duration < n or bool(n) != bool(turns) or
                        (n <= 1 and row["end"] != row["first"]) or
                        not math.isclose(float(row["reward"]), gamma ** duration if hit else failure, rel_tol=1e-13)):
                    raise ValueError(f"{solo}: invalid self dialogue at {i}")
                stats["self_success"] += hit
                if initial != goal:
                    stats["self_mismatch_success"] += hit
                    stats["self_mismatch_turns"] += n
                    stats["self_max_turns"] = max(stats["self_max_turns"], n)
            stats["mismatch"] += initial != goal
            if initial != goal and end == goal:
                stats["mismatch_success"] += 1
                stats["mismatch_success_steps"] += steps
            stats["first"] += first["after"] == goal
            stats["success"] += end == goal
            stats["silent"] += not turns
            if not turns and initial != goal:
                stats["wrong_silence"] += 1
                silences[role, initial, goal] += 1
            stats["turns"] += len(turns)
            stats["symbols"] += sum(lengths)
            stats["max_turns"] = max(stats["max_turns"], len(turns))
            stats["max_length"] = max(stats["max_length"], max(lengths, default=0))
            stats["lost"] += end != goal and any(r["before"] == goal for r in turns)
            if turns and initial != goal:
                stats["probes"] += 1
                group = groups[role, initial]
                for field in ("goal", "after", "self_after", "writes", "self_writes"):
                    group[field][first[field]] += 1
                stats["partner_hits"] += first["after"] == goal
                stats["self_hits"] += first["self_after"] == goal
                stats["agreement"] += first["after"] == first["self_after"]
                stats["action_agreement"] += first["writes"] == first["self_writes"]
            previous = None
            for r in turns:
                x, y, msg, ops = r["before"], r["after"], r["message"], r["writes"]
                key = role, x, msg
                outcomes[key][y] += 1
                actions[key][ops] += 1
                stats["writes"] += len(ops)
                stats["no_write"] += not ops
                stats["unchanged"] += x == y
                stats["unchanged_unmet"] += x == y and x != goal
                stats["repeated"] += key == previous
                stats["at_goal"] += x == goal
                stats["left_goal"] += x == goal and y != goal
                previous = key
            if detail:
                who = ("甲→乙", "乙→甲")[int(role)]
                writer.writerow([i, who, *map(bits, (initial, goal, first["after"], end)), len(turns),
                                 " ／ ".join(map(describe_turn, sequence)),
                                 " ／ ".join(bits(r["self_after"]) for r in turns), steps, reward])
                routes[initial, goal, who][tuple((r["message"], r["after"]) for r in turns)] += 1
        if paired and next(self_rows, None) is not None:
            raise ValueError(f"{solo}: unexpected extra trials")
    # Every role, initial state and goal occurs exactly once per 32 evaluations.
    stats["always_silent"] = sum(n == checkpoint["trials"] // 32 for n in silences.values())
    if stats["probes"] + stats["wrong_silence"] != stats["mismatch"]:
        raise ValueError(f"{suffix}: incomplete first response counts")
    if any(stats[k] != v for k, v in checkpoint.items() if k in stats):
        raise ValueError(f"{suffix}: progress mismatch")
    stats["partner_expected"] = expected_matches(groups, "goal", "after")
    stats["self_expected"] = expected_matches(groups, "goal", "self_after")
    stats["agreement_expected"] = expected_matches(groups, "after", "self_after")
    stats["action_expected"] = expected_matches(groups, "writes", "self_writes")
    stats["modal_action"] = sum(max(c.values()) for c in actions.values())
    stats["modal_outcome"] = sum(max(c.values()) for c in outcomes.values())
    stats["singletons"] = sum(c.total() == 1 for c in outcomes.values())
    if detail:
        print(detail_path)
        for (x, g, who), counts in sorted(routes.items()):
            path, n = counts.most_common(1)[0]
            print(who, bits(x), bits(g), f"{n}/{counts.total()}",
                  " / ".join(f"{m}→{bits(y)}" for m, y in path) or "EOS")
    return stats


def checkpoints(settings, seed, passes, repeats):
    """Ignore stale files from a previous attempt when a new curve exists."""
    name = f"{settings}_seed{seed}"
    path = RAW / f"progress-{name}.csv"
    partial = path.with_suffix(".csv.partial")
    if partial.exists():
        path = partial
    if not path.exists():
        return {}
    with path.open() as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    times = [r["pass"] for r in rows]
    if (times and (times[0] != (passes if "_from" in settings else 0) or times != sorted(set(times)) or times[-1] > passes)
            or any(r["trials"] != 32 * repeats for r in rows)
            or path != partial and (not times or times[-1] != passes)):
        raise ValueError(f"invalid progress: {path}")
    result = {}
    for row in rows:
        t = row["pass"]
        if t == passes and path == partial:
            continue
        if t in snapshots(passes, settings):
            paths = [RAW / f"{prefix}-{name}_at{t}.csv" for prefix in ("dialogue", "turns")]
            if any(not p.exists() or p.with_suffix(".csv.partial").exists() for p in paths):
                if path == partial and t == times[-1]:
                    continue
                raise ValueError(f"missing snapshot: {name} at {t}")
        result[t] = row
    return result


def snapshots(passes, settings):
    if "_from" in settings:
        return {passes}
    return {(passes + d - 1) // d for d in (8, 4, 2, 1)}


def report(settings, seeds, passes, repeats):
    records = []
    points = snapshots(passes, settings)
    if "_from" not in settings:
        points.add(0)
    for seed in seeds:
        curve = checkpoints(settings, seed, passes, repeats)
        for t in sorted(points):
            row = dict(settings=settings, seed=seed, step=t, status="incomplete")
            if t in curve:
                row.update(status="complete", trials=curve[t]["trials"])
                if t:
                    row.update(inspect(f"{settings}_seed{seed}", curve[t], False))
                else:
                    row.update({k: v for k, v in curve[t].items() if k != "pass"})
            records.append(row)
    dest = RAW / f"summary-{settings}.csv"
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(dest)
    for t in sorted(points):
        data = [r for r in records if r["step"] == t and r["status"] == "complete"]
        print(t, "completed", len(data), "of", len(seeds),
              "missing", sorted(set(seeds) - {r["seed"] for r in data}))
        if not data:
            continue
        for field in ("first", "success"):
            values = [r[field] / r["trials"] for r in data]
            print(field, "mean, median, min, max", *(f"{f(values):.2%}" for f in (mean, median, min, max)))
        if not t:
            continue
        for key in ("partner_hits", "self_hits", "wrong_silence"):
            values = [r[key] / r["mismatch"] for r in data]
            print(key, "initially unequal, including silence", f"{mean(values):.3%}")
        paired = [r for r in data if "self_mismatch_success" in r]
        if paired:
            print("paired", len(paired), "first partner/self, final partner/self",
                  *(f"{mean(r[k] / r['mismatch'] for r in paired):.3%}" for k in
                    ("partner_hits", "self_hits", "mismatch_success", "self_mismatch_success")))
            both = sum(min(r["mismatch_success"], r["self_mismatch_success"]) * 10 >=
                       9 * r["mismatch"] for r in paired)
            print("both final rates at least 90%", both, "of", len(paired))
        print("always silent on initially unequal tasks",
              sum(r["always_silent"] for r in data), "of", 24 * len(data))
        for key in ("steps", "turns", "reward_sum"):
            print("mean", key, f"{mean(r[key] / r['trials'] for r in data):.4f}")
        for observed, expected in (("partner_hits", "partner_expected"), ("self_hits", "self_expected"),
                                   ("agreement", "agreement_expected"), ("action_agreement", "action_expected")):
            probes = [r for r in data if r["probes"]]
            if probes:
                values = [mean(r[key] / r["probes"] for r in probes) for key in (observed, expected)]
                print(observed, "nonempty only: observed, shuffled, difference", *(f"{v:.3%}" for v in (*values, values[0]-values[1])))
        print("max turns", max(r["max_turns"] for r in data), "max length", max(r["max_length"] for r in data))

    return {(r["step"], r["seed"]): r for r in records if r["step"] and r["status"] == "complete"}


def compare_failures(reports):
    """Pair by seed and evaluation step, holding all other settings fixed."""
    for settings, treatment in reports.items():
        control = re.sub(r"_failure[^_]+", "", settings)
        if control == settings or control not in reports:
            continue
        baseline = reports[control]
        keys = treatment.keys() & baseline.keys()
        print("paired", settings, "minus", control, "(percentages in points)")
        for step in sorted({t for t, _ in keys}):
            pairs = [(baseline[k], treatment[k]) for k in sorted(keys) if k[0] == step]
            print(step, "pairs", len(pairs))
            for key, denominator in (("wrong_silence", "mismatch"), ("partner_hits", "mismatch"),
                                     ("self_hits", "mismatch"), ("success", "trials"),
                                     ("steps", "trials"), ("turns", "trials")):
                scale = 1 if key in ("steps", "turns") else 100
                values = [(scale * a[key] / a[denominator], scale * b[key] / b[denominator])
                          for a, b in pairs]
                delta = [b - a for a, b in values]
                se = stdev(delta) / math.sqrt(len(delta)) if len(delta) > 1 else math.nan
                print(key, "control, treatment, difference, SE",
                      *(f"{v:.3f}" for v in (*map(mean, zip(*values)), mean(delta), se)))
            print("always silent, control and treatment",
                  *(sum(r["always_silent"] for r in group) for group in zip(*pairs)))


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, default=0, help="inspect one population")
    mode.add_argument("--report", type=int, nargs="+", metavar="SEED", help="compare populations")
    parser.add_argument("--step", type=int, help="inspect this snapshot instead of the last available")
    parser.add_argument("--gamma", type=float, help="only runs with this explicit discount")
    parser.add_argument("--failure-reward", type=float, help="only this terminal failure reward")
    parser.add_argument("--from-pass", type=int, help="only segments starting at this checkpoint")
    parser.add_argument("--passes", type=int, help="only runs planned for this many passes")
    args = parser.parse_args()
    seeds = args.report or [args.seed]
    if len(set(seeds)) != len(seeds) or min(seeds) < 0 or (args.report and args.step is not None):
        parser.error("use distinct nonnegative seeds, --step only with --seed")
    groups = {}
    for path in RAW.glob("progress-direct*_seed*.csv*"):
        m = re.fullmatch(r"progress-(direct_lr[^_]+(?:_gamma[^_]+)?(?:_failure[^_]+)?(?:_from[0-9]+)?_passes(\d+)_repeats(\d+))_seed(\d+)\.csv(?:\.partial)?", path.name)
        if m and int(m[4]) in seeds:
            if args.gamma is not None and ("_gamma" not in m[1] or discount(m[1]) != args.gamma):
                continue
            if args.failure_reward is not None and failure_reward(m[1]) != args.failure_reward:
                continue
            if args.from_pass is not None and f"_from{args.from_pass}_" not in m[1]:
                continue
            if args.passes is not None and int(m[2]) != args.passes:
                continue
            groups[m[1]] = int(m[2]), int(m[3])
    if not groups:
        parser.error("no results for these seeds")
    reports = {}
    shown = False
    for settings, (passes, repeats) in sorted(groups.items()):
        if args.report:
            reports[settings] = report(settings, seeds, passes, repeats)
        else:
            curve = checkpoints(settings, args.seed, passes, repeats)
            available = snapshots(passes, settings) & curve.keys()
            step = args.step if args.step is not None else max(available, default=None)
            if step not in available:
                continue
            shown = True
            print(settings, "step", step, "of", passes)
            print(inspect(f"{settings}_seed{args.seed}", curve[step], True))
    if args.report:
        compare_failures(reports)
    elif not shown:
        parser.error("no completed snapshot at the requested step")


if __name__ == "__main__":
    main()
