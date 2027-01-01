"""Recheck model selection and reported exploration results from CSV alone."""
import csv
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT/name).open() as source:
        return list(csv.DictReader(source))


def models():
    rows = [r for r in read('../../v2.0/factorial_runs.csv')
            if r['rounds']=='10000' and r['condition'] in ('2D','3D')]
    estimates = {}
    for model in sorted({r['model'] for r in rows}):
        sample = [r for r in rows if r['model']==model]
        assert len(sample)==8
        assert {(r['condition'],int(r['seed'])) for r in sample} == {
            (c,s) for c in ['2D','3D'] for s in range(100,104)}
        rates = [100*float(r['other_last']) for r in sample]
        estimates[model] = mean(rates),stdev(rates),min(rates)
        print(model,*(f'{v:.2f}' for v in estimates[model]))
    for col,choose in enumerate([max,min,max]):
        assert choose(estimates,key=lambda k:estimates[k][col])=='rnn_independent_none'


def audit():
    decisions = read('explore_decisions.csv')
    seeds = range(800,808)
    sizes = (2,3,5,9)
    assert [int(d['seed']) for d in decisions]==list(seeds)
    complete = read('explore_completion.csv')
    evaluations = read('explore_runs.csv')
    plan = {(s,n) for s in seeds for n in sizes}
    assert len(complete)==len(plan) and all(r['status']=='complete' for r in complete)
    assert {(int(r['seed']),int(r['size'])) for r in complete}==plan
    directions = read('explore_directions.csv')
    people = read('explore_individual.csv')
    train = read('explore_training.csv')
    probes = read('explore_probes.csv')
    rates = {}
    for d in decisions:
        s = int(d['seed'])
        for n in sizes:
            def match(r):
                return int(r['seed'])==s and int(r['size'])==n and r['rounds']=='10000'
            pairs = [r for r in directions if match(r)]
            assert len(pairs)==n*(n-1)
            assert {(int(r['speaker']),int(r['listener'])) for r in pairs} == {
                (i,j) for i in range(n) for j in range(n) if i!=j}
            t, = filter(match,train)
            p, = filter(match,probes)
            assert sum(int(r['received']) for r in pairs)==int(t['received'])
            assert all(int(r['assigned'])*(n-1)==160000 and int(r['n'])*(n-1)==1920 for r in pairs)
            wins = sum(int(r['last']) for r in pairs)
            result, = [r for r in evaluations if match(r) and r['matched']==r['own']=='0']
            for field in ('first','last','silent','fast','time','turns','message_cuts','dialogue_cuts'):
                assert sum(int(r[field]) for r in pairs)==int(result[field])
            for role in ('speaker','listener'):
                participants = [r for r in people if r['role']==role and int(r['seed'])==s
                                and int(r['size'])==n]
                assert len(participants)==n and all(int(r['n'])==1920 for r in participants)
                for col in ('first','last','silent','message_cuts','dialogue_cuts'):
                    assert sum(int(r[col]) for r in participants)==sum(int(r[col]) for r in pairs)
            assert wins==int(d[f'last_{n}'])
            rates[s,n] = Fraction(wins,1920*n)
            task = rates[s,n]>=Fraction(9,10)
            use = int(p['length_changed'])>0 and wins-int(p['length_last'])>=96*n
            assert str(task)==d[f'task_{n}'] and str(task and use)==d[f'joint_{n}']
        assert float(rates[s,9]-rates[s,2])==float(d['difference'])
    for row in read('explore_summary.csv'):
        if row['rounds']=='10000':
            a = [float(rates[s,int(row['size'])]) for s in seeds]
            assert mean(a)==float(row['last']) and stdev(a)==float(row['last_sd'])
    contrasts = read('explore_contrasts.csv')
    for row in contrasts:
        sample = [float(row[str(s)]) for s in seeds if row[str(s)]]
        assert len(sample)==int(row['n'])
        assert math.isclose(mean(sample),float(row['mean']),abs_tol=1e-12)
        assert math.isclose(stdev(sample)/math.sqrt(len(sample)),float(row['se']),abs_tol=1e-12)
        if row['metric']=='last' and row['rounds']=='10000':
            for s in seeds:
                diff = float(rates[s,int(row['size'])]-rates[s,2])
                assert math.isclose(float(row[str(s)]),diff,abs_tol=1e-12)
    print(len(complete),'runs,',len(directions),'directions,',len(contrasts),'contrasts OK')


if __name__=='__main__':
    models()
    audit()
