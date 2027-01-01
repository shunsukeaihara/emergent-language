"""Summarize all matched failures, adoption order and within-word evidence."""

from pathlib import Path
from collections import Counter, defaultdict
import csv, gzip
from diagnose import dump

root = Path("raw")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


results = []
for row in read(root / "outcomes.csv"):
    i = row["id"]
    base = root / i
    dest = base / "analyze"
    firstheard = {}
    firstsaid = {}
    final = set()
    seen = set()
    changed = set()
    with gzip.open(base / "formation.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            k = r["agent"], r["x"], r["m"], r["y"]
            if int(r["heard"]):
                firstheard.setdefault(k, int(r["step"]))
            if float(r["after"]):
                firstsaid.setdefault(k, int(r["step"]))
            if float(r["final"]):
                final.add(k)
            if float(r["before"]) and not float(r["after"]):
                changed.add(k)
    order = Counter(
        (
            "unheard"
            if k not in firstheard
            else (
                "no_eval"
                if k not in firstsaid
                else (
                    "same"
                    if firstheard[k] == firstsaid[k]
                    else (
                        "heard_first" if firstheard[k] < firstsaid[k] else "spoke_first"
                    )
                )
            )
        )
        for k in final
    )
    modes = read(dest / "adjacent.csv")
    equal = [z for z in modes if z["common"]]
    allhit = sum(all(int(z[f"hit{j}"]) > 0 for j in range(3)) for z in equal)
    # Same-length alternative forms for distinct adjacent targets.
    places = defaultdict(list)
    for r in modes:
        for j in range(3):
            if r[f"s{j}"]:
                places[j, r["x"]].append(r[f"s{j}"])
    alternative = sum(
        any(len(a) == len(b) and a != b for a in words for b in words)
        for words in places.values()
    )
    errors = read(dest / "errors.csv") if (dest / "errors.csv").exists() else []
    pair = Counter(
        "same" if z["id"].split("-")[:4] == z["other"].split("-")[:4] else "other"
        for z in errors
    )
    branches = Counter(z["branch"] for z in errors)
    paths = read(dest / "classes.csv")
    no_op = sum(z["zero"] == "True" and z["ok"] == "1" for z in paths)
    results.append(
        dict(
            id=i,
            final=len(final),
            **{
                k: order[k]
                for k in ("heard_first", "same", "spoke_first", "unheard", "no_eval")
            },
            heard_unused=len(firstheard.keys() - firstsaid.keys()),
            disappeared=len(changed),
            common48=len(equal),
            all_hit_once=allhit,
            same_length48=alternative,
            no_op=no_op,
            errors=len(errors),
            same_pair=pair["same"],
            message=branches["message"],
            response=branches["response"],
            unmatched=branches["unmatched"],
        )
    )
dump(root / "interpretation.csv", results)
print({k: sum(z[k] for z in results) for k in results[0] if k != "id"})
