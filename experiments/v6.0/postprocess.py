"""Collect explicit review evidence from the two 8-checkpoint windows."""

from pathlib import Path
import sys, json
from audit import status
from collections import Counter

root = Path("raw")
for id in range(9, 73):
    d = root / str(id)
    state, step, bank = status(root, id)
    if state != "inspect":
        continue
    files = sorted(d.glob("[0-9]*.json"), key=lambda p: int(p.stem))
    if not files or int(files[-1].stem) != step:
        continue
    curr = json.loads(files[-1].read_text())
    before = json.loads(files[-2].read_text()) if len(files) > 1 else curr
    print(
        id,
        step // 1000,
        (step - before["step"]) // 1000,
        before["n"],
        curr["n"],
        curr["min"],
        Counter(curr["categories"]).most_common(1)[0],
        curr["repeated"],
        round(float(curr["confidence_s"]), 3),
        round(max(map(float, curr["W"])), 1),
    )
