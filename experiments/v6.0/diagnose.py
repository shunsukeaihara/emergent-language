"""Failure paths, nearest paired successes and dialogue costs from verified traces."""

from pathlib import Path
import csv, sys, json, math
from audit import read, status
from measures import *

root = Path("raw")


def dump(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pathrow(key, value):
    i, j, x, g, k = key
    turns, t, reason, ok = value
    msgs = [m for _, m, *_ in turns if m]
    steps = [z for z in turns if z[-1] != None]
    positions = [x] + [u[-1] for u in steps]
    costs = sum(len(a or "") for _, _, a, _, _ in turns)
    repeat = loop(turns)
    escape = "none"
    if repeat:
        b, n = repeat
        escape = "no_exit"
        changed = False
        for r in range(b + 2 * n, len(steps)):
            original = steps[b + (r - b) % n]
            changed |= steps[r][1] != original[1]
            if steps[r][-1] != original[-1]:
                escape = "word" if changed else "response"
                break
    passed = any(g in path and y != g for _, _, _, path, y in turns)
    resume = any(pos == g and m for pos, m, *_ in turns)
    hit = g in positions[1:]
    route = (
        "silent"
        if not msgs
        else (
            "loop"
            if repeat
            else (
                "return"
                if len(set(positions)) != len(positions)
                else "direct" if len(steps) == 1 else "chain"
            )
        )
    )
    return dict(
        id="-".join(map(str, key)),
        i=i,
        j=j,
        x=x,
        g=g,
        k=k,
        ok=ok,
        end=reason,
        route=route,
        escape=escape,
        cycle=repeat[1] if repeat else 0,
        zero=any(a == "" and y != None for _, _, a, _, y in turns),
        passed=passed,
        hit=hit,
        resumed=resume,
        d=dist(x, g),
        T=t,
        ops=costs,
        symbols=t - costs,
        words=len(msgs),
        kinds=len(set(msgs)),
        excess=costs - dist(x, g),
        E=ok * (1 + dist(x, g)) / max(t, 1),
        stop=positions[-1],
        first=msgs[0] if msgs else "-",
    )


def run(id, label=None):
    state, step, bank = status(root, id)
    if label:
        step = int(label)
    label = label or (
        "analyze"
        if state == "reached"
        else "confirm" if state == "unconfirmed" else step
    )
    bank = {"analyze": 2047, "confirm": 2046}.get(
        label, step // 5000 + 2 * (step // 5000 >= 2046)
    )
    scores, data = read(root, id, label, step, bank, True)
    dest = root / str(id) / str(label)
    dest.mkdir(exist_ok=True)
    rows = []
    words = Counter()
    docs = Counter()
    contexts = Counter()
    matched = []
    for key, v in data.items():
        i, j, x, g, k = key
        if x == g:
            matched.append(pathrow(key, v))
            continue
        row = pathrow(key, v)
        rows.append(row)
        seen = set()
        turns = v[0]
        for index, (p, m, a, path, y) in enumerate(turns):
            if not m:
                continue
            words[m] += 1
            seen.add(m)
            nxt = turns[index + 1][1] if index + 1 < len(turns) else None
            contexts[i, j, p, g, m, a, y, nxt] += 1
        docs.update(seen)
    assert (
        len(rows) == 7200
        and len(matched) == 480
        and sum(z["ok"] for z in rows) == sum(scores)
    )
    dump(dest / "paths.csv", rows)
    dump(dest / "matched.csv", matched)
    dump(
        dest / "words.csv",
        [dict(word=m, n=n, dialogs=docs[m]) for m, n in words.most_common()],
    )
    with (dest / "responses.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow("speaker listener x g word actions stop next n".split())
        for key, count in contexts.most_common():
            writer.writerow([*key, count])
    good = [z for z in rows if z["ok"]]
    bad = [z for z in rows if not z["ok"]]
    print(
        id,
        label,
        len(good),
        scores,
        "matched",
        sum(z["ok"] for z in matched),
        "words",
        words.most_common(5),
    )
    for group in (bad, good):
        print(
            len(group),
            Counter(z["route"] for z in group),
            Counter(z["end"] for z in group),
            {
                k: sum(bool(z[k]) for z in group)
                for k in ("hit", "passed", "resumed", "zero")
            },
            Counter(z["i"] for z in group),
        )
    print("fail targets", Counter((z["i"], z["g"]) for z in bad).most_common(6))
    if label == "analyze":
        results = {}
        for conditional in (False, True):
            r, l = metrics(data, conditional)
            results[str(conditional)] = r
            if not conditional:
                print(
                    {
                        k: r.get(k)
                        for k in [
                            "all_C",
                            "all_P",
                            "all_other",
                            "near_D",
                            "near_J",
                            "L",
                            "common",
                            "coverage",
                        ]
                    }
                )
        results["E"] = mean(z["E"] for z in rows)
        results["cost"] = {
            k: sum(z[k] for z in rows) / len(good)
            for k in ("symbols", "words", "ops", "T")
        }
        (dest / "metrics.json").write_text(json.dumps(results, indent=2))
        print(results["E"], results["cost"])


if __name__ == "__main__":
    run(int(sys.argv[1]), *sys.argv[2:])
