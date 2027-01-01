"""Evidence for the 10k review. Do not assign a plateau on the basis of accuracy alone."""

from diagnose import *
from curve import curve


def evidence(id, step):
    rows = list(curve(id))
    n = step // 5000
    hist = rows[:n]
    last = hist[-1]
    data = read(root, id, step, step, n + 2 * (n >= 2046), True)[1]
    paths = [pathrow(k, v) for k, v in data.items() if k[2] != k[3]]
    bad = [z for z in paths if not z["ok"]]
    good = [z for z in paths if z["ok"]]
    targets = Counter((z["i"], z["g"]) for z in bad)
    categories = Counter(
        (
            "length"
            if z["end"] == 1
            else (
                "no_start"
                if not z["words"]
                else (
                    "continued"
                    if z["hit"]
                    else (
                        "passed"
                        if z["passed"]
                        else "premature" if not z["end"] else "timeout"
                    )
                )
            )
        )
        for z in bad
    )
    out = dict(
        step=step,
        n=len(bad),
        min=last[4],
        train=last[12],
        pairs=last[13],
        pg=last[14],
        local=last[15],
        motor=last[16],
        speech=last[17],
        confidence_s=last[24],
        confidence_a=last[29],
        W=last[30:33],
        top=targets.most_common(3),
        categories=categories,
        repeated=sum(bool(z["cycle"]) for z in bad),
        repeated_success=sum(bool(z["cycle"]) for z in good),
    )
    for field, col in [("overall", 3), ("worst", 4)]:
        out[field] = [r[col] for r in hist[-8:]]
    print(
        id,
        step,
        len(bad),
        last[4],
        categories.most_common(2),
        targets.most_common(1),
        out["repeated"],
        flush=True,
    )
    return out


if __name__ == "__main__":
    for s in sys.argv[1:]:
        id = int(s)
        state, step, bank = status(root, id)
        if state != "inspect":
            continue
        path = root / s / f"{step}.json"
        if not path.exists():
            path.write_text(json.dumps(evidence(id, step), indent=2))
