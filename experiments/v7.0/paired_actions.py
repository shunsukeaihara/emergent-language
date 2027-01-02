"""Post-hoc check on common first deliveries and matched solo trial IDs."""
from pathlib import Path
from statistics import mean
from compare import root, read, load, dump
from self_eval import endpoint


def firsts(i):
    solo = load(root/str(i), 40000)
    _, data = read(root, i, 40000, 40000, 8, True)
    rows = {}
    for key, (turns, cost, reason, ok) in data.items():
        speaker, listener, x, g, repeat = key
        if x == g or turns[0][1] is None:
            continue
        _, m, actions, path, y = turns[0]
        p, stops, samples, _ = solo[speaker,x,g]
        rows[key] = dict(
            initial=p[int(actions[0]) if actions else 4],
            stopped=stops[y]/10 if y is not None else 0,
            direct=int(y == g),
            success=ok,
            own=endpoint(x, samples[repeat]) == g,
            sameStart=int(y == x),
        )
    return rows


def main():
    rows = []
    for a,b in [(5,11),(6,12),(5,13),(6,14),(7,15),(8,16)]:
        before, after = firsts(a), firsts(b)
        common = sorted(before.keys() & after.keys())
        for scope, keys in [
            ('both_delivered', common),
            ('also_both_solo_success', [k for k in common if before[k]['own'] and after[k]['own']]),
        ]:
            for i,d in [(a,before),(b,after)]:
                row = dict(base=a, variant=b, scope=scope, id=i, n=len(keys))
                for field in ('initial','stopped','direct','sameStart','success'):
                    row[field] = mean(d[k][field] for k in keys) if keys else None
                rows.append(row)
    dump(Path('paired_actions.csv'), rows)


if __name__ == '__main__':
    main()
