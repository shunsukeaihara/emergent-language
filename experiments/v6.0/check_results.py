"""Check the complete direction stage against the preregistered assignment."""

import csv
from collections import Counter
from pathlib import Path
from audit import read

root = Path("raw")


def records(name):
    return list(csv.DictReader((root / (name + ".csv")).open()))


ledger = records("ledger")
assert len(ledger) == 480
assert (root / "plan").read_bytes() == Path("plan.txt").read_bytes()
assert all(r["state"] == "pending" for r in ledger[72:])
active = ledger[:72]
reached = {int(r["id"]) for r in active if r["state"] == "reached"}
assert all(
    {int(r["id"]) for r in records(name)} == reached
    for name in ["outcomes", "history", "words", "interpretation", "metrics", "costs"]
)
for r in active:
    i = int(r["id"])
    step = int(r["rounds"])
    base = root / str(i)
    label = (
        "analyze"
        if i in reached
        else "confirm" if r["state"] == "unconfirmed" else str(step)
    )
    bank = 2047 if i in reached else 2046 if label == "confirm" else step // 5000
    scores, data = read(root, i, label, step, bank, True)
    assert sum(scores) == int(r["endpoint"])
    paths = list(csv.DictReader((base / label / "classes.csv").open()))
    assert len(paths) == len({v["id"] for v in paths}) == 7200
    counts = Counter()
    docs = Counter()
    for row in paths:
        key = tuple(map(int, row["id"].split("-")))
        turns, t, reason, s = data[key]
        assert key[2] != key[3] and (s, t, reason) == tuple(
            int(row[k]) for k in ["ok", "T", "end"]
        )
        words = [z[1] for z in turns if z[1]]
        counts.update(words)
        docs.update(set(words))
    assert counts == Counter(
        {
            v["word"]: int(v["n"])
            for v in csv.DictReader((base / label / "words.csv").open())
        }
    )
    assert docs == Counter(
        {
            v["word"]: int(v["dialogs"])
            for v in csv.DictReader((base / label / "words.csv").open())
        }
    )
    if i in reached:
        assert min(read(root, i, "confirm", step, 2046, True)[0]) >= 1176
        assert sum(int(z["n"]) for z in records("words") if int(z["id"]) == i) == sum(
            counts.values()
        )
print(
    len(active),
    "endpoints;",
    len(reached),
    "confirmed populations; paths and word counts OK",
)
