"""Collect verified final endpoints. Incomplete cases remain in the ledger."""

import csv, json, sys
from statistics import mean, median, stdev
from itertools import combinations
from curve import root, curve
from audit import status, read
from diagnose import dump
from collections import Counter


def collect(ids):
    ledger = []
    summary = []
    groups = []
    costs = []
    words = []
    held = {}
    metrics = []
    series = []
    for id in ids:
        phase, seed, pg, w, r, n, e, g, solo, d, s, ts, ta = (
            (root / "plan").read_text().splitlines()[id - 1].split()
        )
        base = root / str(id)
        state, step, bank = status(root, id)
        if not step:
            state = "pending"
        if state == "inspect" and (base / "decision").exists():
            at, state, *reason = (base / "decision").read_text().split()
            assert int(at) == step and state in ("unstable", "plateau") and reason
        row = dict(
            id=id,
            phase=phase,
            seed=seed,
            pg=pg,
            w=w,
            r=r,
            n=n,
            role=e,
            generator=g,
            solo=solo,
            motor=d,
            speech=s,
            ts=ts,
            ta=ta,
            state=state,
            rounds=step,
            dialogs=48 * step,
            self_trials=int(solo) * 48 * step,
        )
        ledger.append(row)
        if not step:
            continue
        h = list(curve(id))
        row.update({})
        row["cpu"] = round(sum(float(z[-1]) for z in h), 5)
        row["last"] = h[-1][3]
        row["minimum"] = h[-1][4]
        label = (
            "analyze"
            if state == "reached"
            else "confirm" if state == "unconfirmed" else step
        )
        dest = base / str(label)
        if state not in ("reached", "unconfirmed", "unstable", "plateau"):
            continue
        if label == "analyze":
            assert (base / "formation.csv.gz").exists()
            series.extend(csv.DictReader((base / "formation.csv").open()))
            result = json.loads((dest / "metrics.json").read_text())
            v = result["False"]
            out = dict(
                id=id,
                confirm=sum(read(root, id, "confirm", step, 2046)[0]),
                E=result["E"],
                **result["cost"]
            )
            for k in (
                "all_C",
                "all_P",
                "all_other",
                "near_D",
                "L",
                "common",
                "coverage",
                "total_keys",
                "near_J",
            ):
                out[k] = v.get(k)
            out["contrast"] = v["all_P"] - v["all_other"]
            summary.append(out)
            for c in ["False", "True"]:
                metrics.extend(
                    dict(id=id, conditional=c, metric=k, value=value)
                    for k, value in sorted(result[c].items())
                )
            costs.extend(csv.DictReader((dest / "distance.csv").open()))
            words.extend(
                dict(id=id, **z) for z in csv.DictReader((dest / "words.csv").open())
            )
        paths = list(csv.DictReader((dest / "classes.csv").open()))
        assert len(paths) == 7200
        cats = list(csv.DictReader((dest / "groups.csv").open()))
        assert sum(int(z["n"]) for z in cats) == 7200
        groups.extend(cats)
        row["endpoint"] = sum(int(z["ok"]) for z in paths)
        assert row["endpoint"] == sum(int(z["success"]) for z in cats)
        row["matched"] = sum(
            int(z["ok"]) for z in csv.DictReader((dest / "matched.csv").open())
        )
        for col in ("passed", "hit", "resumed", "zero", "cycle"):
            for flag in "01":
                row[col + flag] = sum(
                    z["ok"] == flag and z[col] not in ("False", "0") for z in paths
                )
    for name, rows in [
        ("ledger", ledger),
        ("outcomes", summary),
        ("groups", groups),
        ("costs", costs),
        ("words", words),
        ("history", series),
        ("metrics", metrics),
    ]:
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            dump(
                root / (name + ".csv"), [{k: r.get(k, "") for k in keys} for r in rows]
            )
    print(Counter(r["state"] for r in ledger))


if __name__ == "__main__":
    collect(range(1, int(sys.argv[1]) + 1))
