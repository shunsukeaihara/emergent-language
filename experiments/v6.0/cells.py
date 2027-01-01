"""Compare observed recurrent cell increments to the pre-interval norm."""

import struct, math, sys, csv
from pathlib import Path
from audit import config
from diagnose import dump

root = Path("raw")
rows = []
for id in range(1, int(sys.argv[1]) + 1):
    last = {}
    series = []
    for p in sorted((root / str(id)).glob("[0-9]*.txt"), key=lambda p: int(p.stem)):
        with p.with_suffix(".bin").open("rb") as f:
            assert f.readline().decode().strip() == config(root, id) + " " + p.stem
            for j in range(3):
                w = struct.unpack("=284d", f.read(284 * 8))
                v = w[64:108]
                if j in last:
                    series.append(
                        dict(
                            id=id,
                            step=int(p.stem),
                            agent=j,
                            before=math.hypot(*last[j]),
                            after=math.hypot(*v),
                            change=math.dist(v, last[j]),
                            link=math.hypot(*w[176:192]),
                        )
                    )
                last[j] = v
    if series:
        rows.append(max(series, key=lambda r: r["change"]))
dump(root / "cell.csv", rows)
