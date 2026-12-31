import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "../self-grounding")
from summarize import one, stats

def output(rows, filename):
    with open(filename, "w") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def describe(rows):
    print(rows[0]["condition"],rows[0]["seed"],"errors",sum(r["errors"] for r in rows),
          "perfect", sum(r["errors"]==0 for r in rows),
          "greedy perfect",sum(r["greedy_end"]==1 for r in rows))
    for k in ("end","worst","self","guess","back","greedy_end","greedy_back"):
        print(k, stats([r[k] for r in rows]))

def main():
    with open("../sender-feedback/results.csv") as f:
        g = [{k:(v if k=="condition" else float(v)) for k,v in r.items()}
             for r in csv.DictReader(f) if r["condition"]=="G"]
    groups = {"G":g}
    for c in "HJ":
        groups[c]=[one(c,s) for s in range(30)]
    for c,rows in groups.items():
        describe(rows)
        if c!="G":
            print(c+"-G",stats([r["end"]-b["end"] for r,b in zip(rows,g,strict=True)]))
    output(groups["H"]+groups["J"],"results.csv")
    chosen=max(groups,key=lambda c:(min(r["end"] for r in groups[c]),
                                    sum(r["end"] for r in groups[c])))
    print("selected",chosen,flush=True)
    if "--confirm" in sys.argv:
        def launch(seed):
            subprocess.run(["./build/experiment",chosen,str(seed)], check=True,
                           stdout=subprocess.DEVNULL)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(launch,range(30,60)))
        rows=[one(chosen,s) for s in range(30,60)]
        describe(rows)
        output(rows,"confirmation.csv")

if __name__ == "__main__":
    main()
