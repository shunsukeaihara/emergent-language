from pathlib import Path
from collections import Counter
import sys

root = Path("raw")
counts = Counter()
cpu = 0
for i in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    base = root / str(i)
    paths = sorted(base.glob("[0-9]*.txt"), key=lambda p: int(p.stem))
    if not paths:
        counts["pending"] += 1
        continue
    h = []
    for path in paths:
        lines = path.read_text().splitlines()
        cpu += float(lines[-1].split()[1])
        h.append(
            [
                int(l.split()[5])
                for l in lines
                if l.startswith("eval") and l.split()[3] == "0"
            ]
        )
    if (base / "analyze.txt").exists():
        state = "reached"
    elif (base / "decision").exists():
        state = "decided"
    elif (base / "confirm.txt").exists():
        state = "confirm"
    elif any(base.glob("*.tmp")):
        state = "training"
    else:
        state = "review"
    counts[state] += 1
    if len(sys.argv) > 3 or state == "training":
        print(
            i,
            state,
            len(h) * 5,
            sum(h[-1]),
            min(h[-1]),
            " ".join(str(round(sum(r) / 72, 1)) for r in h[-4:]),
        )
print(counts, round(cpu), "CPU s")
