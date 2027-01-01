"""Synthetic ranking, including no eligible paired replication."""

import csv, tempfile
from pathlib import Path
from select_conditions import selection

with tempfile.TemporaryDirectory() as d:
    base = Path(d)
    plan = [r.split() for r in Path("plan.txt").read_text().splitlines()[:424]]

    def write(eligible):
        with (base / "ledger.csv").open("w") as f, (base / "outcomes.csv").open(
            "w"
        ) as h:
            a = csv.writer(f)
            b = csv.writer(h)
            a.writerow(
                "id phase seed pg w r n role generator solo motor speech ts ta state".split()
            )
            b.writerow(["id", "near_J", "E"])
            for i, row in enumerate(plan):
                ok = eligible or row[2] != "1"
                a.writerow([i, *row, "reached" if ok else "unstable"])
                if ok:
                    b.writerow([i, int(row[5] == "2"), int(row[4] == "5")])

    write(True)
    assert selection(base, "repeat") == []
    assert selection(base, "validation") == [(1, 5, 2)]
    write(False)
    assert selection(base, "validation") == []
print("selection OK")
