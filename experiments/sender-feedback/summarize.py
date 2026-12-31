import sys
import csv
sys.path.insert(0, "../self-grounding")
from summarize import report, stats

report("FG")
old = list(csv.DictReader(open("../self-grounding/results.csv")))
new = list(csv.DictReader(open("results.csv")))
for i in (0,30):
    pairs = list(zip(old[i:i+30], new[i:i+30], strict=True))
    assert all(a["seed"]==b["seed"] for a,b in pairs)
    print(new[i]["condition"]+"-"+old[i]["condition"],
          stats([float(b["end"])-float(a["end"]) for a,b in pairs]))
