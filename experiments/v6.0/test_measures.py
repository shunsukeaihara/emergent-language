from audit import replay
from measures import *


def sample(s):
    return replay("0 1 " + s)


assert sample("0 0 0 2 | 0 0 1 1")[1][0][1] is None
assert sample("0 1 0 2 | 0 0 0 -1")[-1] == 0
assert sample("0 1 0 " + "0" * 17 + " | 16 1 0 -1")[3] == 1
_, turns, t, r, s = sample("0 2 0 02:34,1;1,2 12:34,2;2,4 2 | 4 0 1 0.96059601")
assert len(turns) == 3 and sum(len(z[2]) for z in turns[:-1]) == dist(0, 2)
for suffix in ["2 | 2 0 0 -1", "02:34,1;1,4 2 | 4 0 1 0.96059601"]:
    assert loop(sample("0 1 0 02:4;0,1 02:4;0,2 " + suffix)[1]) == (0, 1)
_, ts, *_ = sample("6 5 0 02:024,2,1;1,3 12:14,5;5,5 2 | 5 0 1 0.9509900499")
_, ts, *_ = sample(
    "6 5 0 02:0224,2,1,0;0,4 12:14,4;4,6 002:34,5;5,9 2 | 9 0 1 0.9135172474836408"
)
assert [(t[0], t[-1]) for t in ts[:-1]] == [(6, 0), (0, 4), (4, 5)]
p = distribution(["a", "a"])
q = distribution(["b"])
assert within([p, p]) == dot(p, p) == 1 and dot(p, q) == 0
assert dot(distribution([0]), distribution([1])) == 0
assert distribution([None, "a"]) == {"a": 0.5}
for rev, motion in product(range(2), repeat=2):
    data = {}
    for i, g, k in product(range(3), [1, 4], range(2)):
        y = g if motion and i != 2 else 0
        m = "b" if rev and i == 2 else "a"
        data[i, (i + 1) % 3, 0, g, k] = ([(0, m, "", (), y)], 1, 0, int(y == g))
    w, l, h = observations(data)
    assert dot(w[0, 1, 0, 1][0], w[2, 0, 0, 1][0]) == 1 - rev
    assert dot(l[1, 0, "a"][0], l[0, 0, m][0]) == 1 - motion
    assert h[0, 1, 0, 1][0] == ({"a": 1} if motion else {})
print("observations OK")
