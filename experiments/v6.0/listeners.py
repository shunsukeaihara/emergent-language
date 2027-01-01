import json, sys
from pathlib import Path
from audit import read, status
from measures import *


def listeners(id):
    root = Path("raw")
    state, step, bank = status(root, id)
    assert state == "reached"
    path = root / str(id) / "analyze"
    data = read(root, id, "analyze", step, bank, True)[1]
    words, stops, hits = observations(data)
    common = {}
    for x, m in sorted({(x, m) for _, x, m in stops}):
        if min(len(stops[i, x, m]) for i in agents) >= 2:
            p = [average(stops[i, x, m]) for i in agents]
            common[f"{x}:{m}"] = mean(dot(p[i], p[j]) for i, j in pairs)
    results = json.loads((path / "metrics.json").read_text())["False"]
    assert avg(common.values()) == results["L"]
    (path / "listeners.json").write_text(json.dumps(common))


if __name__ == "__main__":
    listeners(int(sys.argv[1]))
