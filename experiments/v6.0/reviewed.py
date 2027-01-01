"""Record human review decisions and supporting counts, independent of the training loop."""

import json
from pathlib import Path
from audit import status
from diagnose import dump

root = Path("raw")
rows = []
for i in range(9, 73):
    base = root / str(i)
    state, step, bank = status(root, i)
    assert state in ("reached", "inspect", "unconfirmed")
    files = sorted(base.glob("[0-9]*.json"), key=lambda p: int(p.stem))
    for p in files:
        d = json.loads(p.read_text())
        (speaker, goal), count = d["top"][0]
        rows.append(
            dict(
                id=i,
                step=d["step"],
                failed=d["n"],
                min=d["min"],
                min8=min(d["overall"]),
                max8=max(d["overall"]),
                speaker=speaker,
                goal=goal,
                failures_of_150=count,
                repeated=d["repeated"],
                repeated_success=d["repeated_success"],
                train=d["train"],
                pairs=d["pairs"],
                pg=d["pg"],
                local=d["local"],
                motor=d["motor"],
                speech=d["speech"],
                confidence_s=d["confidence_s"],
                confidence_a=d["confidence_a"],
                **{
                    k: d["categories"].get(k, 0)
                    for k in [
                        "no_start",
                        "length",
                        "premature",
                        "continued",
                        "passed",
                        "timeout",
                    ]
                },
            )
        )
    if state == "inspect":
        assert len(files) >= 2 and int(files[-1].stem) == step
        assert (base / str(step) / "classes.csv").exists()
        label = "plateau" if i in (57,) else "unstable"
        (base / "decision").write_text(
            f"{step} {label} {max(d['categories'],key=d['categories'].get)} speaker={speaker} goal={goal} failures={count}/150\n"
        )
dump(root / "review.csv", rows)
