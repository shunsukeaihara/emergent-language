"""Cross-speaker inner products after conditioning on length."""
from collections import Counter
from itertools import combinations


def alignment(words, states):
    residuals = []
    for i in range(3):
        v = {}
        for x in range(states):
            goals = [g for g in range(states) if x != g]
            pooled = Counter()
            for g in goals:
                pooled.update(words[i,x,g])
            lengths = Counter()
            for w,n in pooled.items():
                if w not in ('.','!'):
                    lengths[len(w)] += n
            for g in goals:
                counts = words[i,x,g]
                totals = Counter()
                for w,n in counts.items():
                    if w not in ('.','!'):
                        totals[len(w)] += n
                for w,n in pooled.items():
                    if w not in ('.','!') and totals[len(w)]:
                        expected = totals[len(w)] * n / lengths[len(w)]
                        v[x,g,w] = (counts[w]-expected) / counts.total()
        residuals.append(v)
    return [sum(a[k]*b.get(k,0) for k in a)/(states*(states-1))
            for a,b in combinations(residuals,2)]
