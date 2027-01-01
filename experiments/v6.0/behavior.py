"""Post hoc path classes and paired counterexamples from the first eight runs."""

from statistics import median
from diagnose import *


def classify(row):
    if not row["words"]:
        return "no_delivery"
    if row["cycle"]:
        return "repeat_" + row["escape"]
    if row["route"] == "return":
        return "revisit"
    if row["resumed"]:
        return "restart_at_goal"
    if row["passed"]:
        return "pass"
    if row["excess"] > 0:
        return "detour"
    if not row["ok"]:
        return "unfinished"
    if row["words"] == 1:
        return "single_shortest"
    return "same_shortest" if row["kinds"] == 1 else "switch_shortest"


def paired(key, d):
    i, j, x, g, k = key
    # Within the same task prefer the same pair, then the same listener.
    for a, b in (
        [(i, j)]
        + [(u, j) for u in agents if u != i and u != j]
        + [(i, u) for u in agents if u != i and u != j]
        + directions
    ):
        for r in range(10):
            target = a, b, x, g, r
            if target not in d or not d[target][-1]:
                continue
            left = d[key][0]
            right = d[target][0]
            for pos, (p, q) in enumerate(zip(left, right)):
                if p != q:
                    return (
                        "-".join(map(str, target)),
                        pos,
                        "message" if p[1] != q[1] else "response",
                        str(p),
                        str(q),
                    )
    return "", -1, "unmatched", "", ""


def report(id):
    state, step, bank = status(root, id)
    label = (
        "analyze"
        if state == "reached"
        else "confirm" if state == "unconfirmed" else step
    )
    if state == "train":
        bank = step // 5000 + 2 * (step // 5000 >= 2046)
    data = read(root, id, label, step, bank, True)[1]
    dest = root / str(id) / str(label)
    dest.mkdir(exist_ok=True)
    groups = defaultdict(list)
    bad = []
    paths = []
    events = Counter()
    forms = Counter()
    act = Counter()
    for key, value in data.items():
        i, j, x, g, k = key
        if x == g:
            continue
        row = pathrow(key, value)
        cat = classify(row)
        row["class"] = cat
        row["reissue"] = max(row["words"] - 1, 0)
        paths.append(row)
        groups[cat].append(row)
        if not row["ok"]:
            other, t, what, left, right = paired(key, data)
            bad.append(
                dict(
                    **row,
                    other=other,
                    turn=t,
                    branch=what,
                    failed=left,
                    successful=right,
                )
            )
        for p, m, a, path, y in value[0]:
            if not m:
                continue
            act[j, p, m, a, y] += 1
            if dist(p, g) == 1:
                forms[i, p, g, m] += 1
                events[j, p, g, m, y] += 1
    assert sum(map(len, groups.values())) == 7200
    dump(dest / "classes.csv", paths)
    if bad:
        dump(dest / "errors.csv", bad)
    summary = []
    for name, rows in sorted(groups.items()):
        summary.append(
            dict(
                id=id,
                label=label,
                category=name,
                n=len(rows),
                success=sum(z["ok"] for z in rows),
            )
        )
    dump(dest / "groups.csv", summary)
    costs = []
    for d in range(7):
        sample = [z for z in paths if not d or z["d"] == d]
        good = [z for z in sample if z["ok"]]
        out = dict(id=id, distance=d or "all", n=len(sample), success=len(good))
        if good:
            for key in ("symbols", "words", "ops", "T", "excess", "reissue"):
                v = sorted(z[key] for z in good)
                out[key + "_median"] = median(v)
                out[key + "_p90"] = v[math.ceil(0.9 * len(v)) - 1]
            out["repeated"] = sum(bool(z["cycle"]) for z in good)
        costs.append(out)
    if state == "reached":
        dump(dest / "distance.csv", costs)
    modes = []
    for x, g in product(range(16), repeat=2):
        if dist(x, g) != 1:
            continue
        values = []
        for i in agents:
            counter = Counter(
                {m: n for (s, p, h, m), n in forms.items() if (i, x, g) == (s, p, h)}
            )
            rank = counter.most_common()
            values.append(
                rank[0][0]
                if rank and (len(rank) == 1 or rank[0][1] > rank[1][1])
                else None
            )
        m = values[0] if len(set(values)) == 1 else None
        row = dict(x=x, g=g, s0=values[0], s1=values[1], s2=values[2], common=m)
        for j in agents:
            row[f"n{j}"] = sum(
                n
                for (l, p, h, w, y), n in events.items()
                if (j, x, g, m) == (l, p, h, w)
            )
            row[f"hit{j}"] = events[j, x, g, m, g]
        modes.append(row)
    dump(dest / "adjacent.csv", modes)
    print(
        id,
        label,
        [(z["category"], z["success"], z["n"] - z["success"]) for z in summary],
    )
    print(
        "same mode",
        sum(bool(z["common"]) for z in modes),
        "adjacent hits",
        sum(n for (_, _, g, _, y), n in events.items() if g == y),
        sum(events.values()),
        "error branches",
        Counter(z["branch"] for z in bad),
    )
    print("all", costs[0])


if __name__ == "__main__":
    from statistics import median

    for id in sys.argv[1:]:
        report(int(id))
