from pathlib import Path
import sys, csv
from audit import read

root = Path("raw")


def curve(id, full=False):
    d = root / str(id)
    paths = sorted(d.glob("[0-9]*.txt"), key=lambda p: int(p.stem))
    for n, p in enumerate(paths, 1):
        step = n * 5000
        assert int(p.stem) == step
        bank = n + (2 if n >= 2046 else 0)
        scores, data = read(root, id, step, step, bank, full)
        lines = p.read_text().splitlines()
        yield [
            id,
            step,
            bank,
            sum(scores),
            min(scores),
            *scores,
            sum(
                int(l.split()[5])
                for l in lines
                if l.startswith("eval") and l.split()[3] == "1"
            ),
            *lines[1].split()[1:],
            *lines[2].split()[1:],
            *lines[3].split()[1:],
            *[l.split()[2] for l in lines[4:7]],
            lines[-1].split()[1],
        ]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            "id step bank success min 01 02 10 12 20 21 matched train_success pairs pg local motor speech solo self_motor symbols eos sat_s peak_s confidence_s actions stop sat_a peak_a confidence_a W0 W1 W2 cpu".split()
        )
    for id in range(1, int(sys.argv[2]) + 1 if len(sys.argv) > 2 else 9):
        rows = list(curve(id, len(sys.argv) > 1 and sys.argv[1] == "verify"))
        if len(sys.argv) > 1:
            writer.writerows(rows)
        else:
            print(
                id,
                " ".join(f"{r[3]/72:.1f}/{r[4]/12:.1f}" for r in rows),
                round(sum(float(r[-1]) for r in rows)),
            )
