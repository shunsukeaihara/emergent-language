import csv
from pathlib import Path
from diagnose import dump

root = Path("raw")
out = []
for r in csv.DictReader((root / "cell.csv").open()):
    if float(r["change"]) <= 2 * float(r["before"]):
        continue
    path = root / r["id"] / (r["step"] + ".checked")
    lines = path.read_text().splitlines()
    header = lines[0].split()
    assert header[:2] == ["verified", r["step"]] and len(lines) == 18

    def terms(line):
        return line.split()

    rows = [terms(l) for l in lines[2:]]
    best = max(rows, key=lambda z: float(z[8]))
    rec = max(rows, key=lambda z: float(z[9]))
    max_seq = max(len(t.split(":")[1].split(",")[0]) - 1 for t in best if ":" in t)
    out.append(
        dict(
            id=r["id"],
            step=r["step"],
            round=header[3],
            listener=header[5],
            before=header[7],
            change=header[9],
            trial=best[0],
            speaker=best[1],
            start=best[2],
            goal=best[3],
            completed=best[4],
            R=best[5],
            baseline=best[6],
            score_norm=best[7],
            pg=best[8],
            max_motor=rec[9],
            longest_response=max_seq,
            reason=best[-3],
        )
    )
dump(root / "updates.csv", out)
