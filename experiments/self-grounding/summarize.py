import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

def one(condition, seed):
    phases = defaultdict(Counter)
    tasks = Counter()
    hits = Counter()
    words = defaultdict(set)
    with open(Path("raw")/f"{condition}{seed}.csv") as f:
        for r in csv.DictReader(f):
            phase, g = r["phase"], r["g"]
            c = phases[phase]
            c.update({k: int(r[k]==g) for k in ("guess","end","self","back")})
            c["n"] += 1
            if phase=="1":
                key = (r["role"],r["x"],g)
                tasks[key] += 1
                hits[key] += r["end"]==g
            if phase=="2":
                words[r["role"],r["x"]].add(r["msg"])
    assert len(tasks)==32 and set(tasks.values())=={160}
    assert [phases[p]["n"] for p in "012"] == [5120,5120,32]
    row = dict(condition=condition, seed=seed, errors=5120-phases["1"]["end"],
               worst=min(hits.values())/160, words=sum(map(len,words.values()))/8)
    for p,prefix in zip("012",("pre_","","greedy_")):
        c=phases[p]
        for k in ("guess","end","self","back"):
            row[prefix+k]=c[k]/c["n"]
    row["gain"]=row["end"]-row["pre_end"]
    return row

def stats(values):
    xs = sorted(values)
    return [round(v*100,4) for v in (xs[0],xs[9],median(xs),xs[20],xs[-1])]

def report(conditions):
    rows = []
    for c in conditions:
        group = [one(c,s) for s in range(30)]
        rows.extend(group)
        print(c,"errors",sum(r["errors"] for r in group),"perfect",sum(r["errors"]==0 for r in group),
              "greedy perfect",sum(r["greedy_end"]==1 for r in group))
        for key in ("pre_end","end","gain","self","guess","back","worst","greedy_end"):
            print(key, stats([r[key] for r in group]))
        print("words", median(r["words"] for r in group))
    if len(conditions)==2:
        print("paired change",stats([b["end"]-a["end"] for a,b in zip(rows,rows[30:])]))
    with open("results.csv","w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

if __name__=="__main__":
    report("PN")
