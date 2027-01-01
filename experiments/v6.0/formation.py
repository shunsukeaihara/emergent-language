"""For each listener experience compare the individual's production at the next evaluation."""

import gzip
from diagnose import *


def trajectory(id):
    state, end, _ = status(root, id)
    assert state == "reached"
    base = root / str(id)
    final = read(root, id, "analyze", end, 2047, True)[1]

    def usage(data):
        w, l, h = observations(data)
        usage = {}
        for i, j, x, g in w:
            for m, f in average(w[i, j, x, g]).items():
                usage[i, x, m, g] = usage.get((i, x, m, g), 0) + f / 2
        return usage, {k: average(rows) for k, rows in l.items()}, h

    final_usage, _, _ = usage(final)
    firstheard = {}
    firstsaid = {}
    previous = {}
    rows = []
    history = []
    for step in range(5000, end + 1, 5000):
        bank = step // 5000
        d = read(root, id, step, step, bank + 2 * (bank >= 2046), True)[1]
        heard = Counter()
        for line in (base / f"{step}.heard").read_text().splitlines():
            i, x, m, y, n = line.split()
            key = int(i), int(x), m[:-1].translate(str.maketrans("01", "ab")), int(y)
            heard[key] += int(n)
            firstheard.setdefault(key, step)
        current, l, h = usage(d)
        for key in current:
            firstsaid.setdefault(key, step)
        for key in sorted(
            heard.keys() | current.keys() | previous.keys() | final_usage.keys()
        ):
            i, x, m, y = key
            if x == y:
                continue
            # Response of each of the other two listeners to the same form at x.
            response = [
                l[j, x, m].get(y, 0) if (j, x, m) in l else "" for j in agents if i != j
            ]
            history.append(
                [
                    step,
                    i,
                    x,
                    m,
                    y,
                    heard[key],
                    previous.get(key, 0),
                    current.get(key, 0),
                    *response,
                    final_usage.get(key, 0),
                ]
            )
        previous = current
        subset = [v for (_, _, x, g, _), v in d.items() if x != g]
        rows.append(
            dict(
                id=id,
                step=step,
                success=sum(v[-1] for v in subset),
                T=mean(v[1] for v in subset),
                reissue=mean(max(0, sum(bool(t[1]) for t in v[0]) - 1) for v in subset),
                heard=len(heard),
                used=len(current),
                vanished=len(set(firstsaid) - set(current)),
                retained=len(set(current) & set(final_usage)),
                heard_unused=len(
                    {k for k in firstheard if k[1] != k[3]} - set(firstsaid)
                ),
            )
        )
    with gzip.open(base / "formation.csv.gz", "wt") as f:
        writer = csv.writer(f)
        writer.writerow(
            "step agent x m y heard before after listener_low listener_high final".split()
        )
        writer.writerows(history)
    dump(base / "formation.csv", rows)
    print(id, rows[0], rows[-1])
    print(
        "final",
        Counter(
            (
                "not_heard"
                if k not in firstheard
                else (
                    "not_seen"
                    if k not in firstsaid
                    else (
                        "earlier"
                        if firstheard[k] < firstsaid[k]
                        else "same" if firstheard[k] == firstsaid[k] else "spoken_first"
                    )
                )
            )
            for k in final_usage
        ),
    )
    for k in sorted(final_usage, key=lambda k: -final_usage[k])[:2]:
        print(
            k, [(row[5], round(row[7], 2)) for row in history if tuple(row[1:5]) == k]
        )


if __name__ == "__main__":
    trajectory(int(sys.argv[1]))
