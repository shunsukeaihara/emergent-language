"""Post hoc: aggregate directions to a fixed 1,920 tasks per person and role."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev

ROOT = Path(__file__).resolve().parent


def aggregate(rows):
    fields = ('n','first','last','silent','message_cuts','dialogue_cuts')
    counts = defaultdict(lambda:[0]*len(fields))
    for row in rows:
        seed,size = int(row['seed']),int(row['size'])
        assert row['rounds']=='10000'
        for role in ('speaker','listener'):
            count = counts[seed,size,int(row[role]),role]
            for i,name in enumerate(fields):
                count[i]+=int(row[name])
    for (seed,size,person,role),values in sorted(counts.items()):
        n,first,last,silent,mc,ac = values
        assert 0<=person<size and 0<=first<=n==1920 and 0<=last<=n
        assert last+silent+mc+ac<=n
        yield dict(seed=seed,size=size,person=person,role=role,**dict(zip(fields,values)),
                   passed=int(10*last>=9*n))


def report(rows):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row['size'],row['role'],row['seed']].append(row)
    paired = defaultdict(dict)
    for n,role,seed in sorted(by_group):
        group=by_group[n,role,seed]
        assert {r['person'] for r in group}==set(range(n))
        values = [r['last']/r['n'] for r in group]
        common = [r['last']/r['n'] for r in group if r['person']<2]
        wins = sum(r['last'] for r in group)
        started = sum(r['n']-r['silent'] for r in group)
        if role=='speaker':
            paired[role,'failure_after_start',n][seed] = 100*(started-wins)/(1920*n)
            if started:
                paired[role,'success_given_start',n][seed] = 100*wins/started
        for label,v in [('passed',mean(r['passed'] for r in group)),
                        ('sd_within',stdev(values)),('agents_0_1',mean(common))]:
            paired[role,label,n][seed]=100*v
    for (role,label,n),group in sorted(paired.items()):
        x=list(group.values())
        print(role,label,n,f'{mean(x):.2f} ± {stdev(x):.2f}',end=' ')
        if n==9:
            base=paired[role,label,2]
            diffs=[group[s]-base[s] for s in group.keys()&base.keys()]
            print(f'delta {mean(diffs):.2f} ± {stdev(diffs):.2f} SE {stdev(diffs)/len(diffs)**.5:.2f}',
                  sum(v>0 for v in diffs),diffs.count(0),sum(v<0 for v in diffs),end='')
        print()


if __name__=='__main__':
    with (ROOT/'explore_directions.csv').open() as src:
        rows=list(aggregate(csv.DictReader(src)))
    report(rows)
    with (ROOT/'explore_individual.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
