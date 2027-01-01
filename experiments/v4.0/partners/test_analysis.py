"""Boundary cases, unequal denominators and corrupted records on the pilot only."""
from fractions import Fraction
from tempfile import TemporaryDirectory
from pathlib import Path
from readings import ROOT, read_run, collect
from summary import gates, classify, summaries, fraction


def case(delta, joint=False):
    return dict(difference=delta,joint_9=joint)


for verify,need in [(False,6),(True,12)]:
    for sign,name in [(-1,'decrease'),(1,'increase')]:
        delta=Fraction(sign,20)
        rows=[case(delta,True) for _ in range(need)]+[case(0) for _ in range(need//3)]
        assert not gates(rows,verify)[name] and gates(rows,verify)['joint_9']
        rows[0]=case((1+need//3)*delta,True)
        assert gates(rows,verify)[name]
        rows[0]=case(None)
        assert not any(gates(rows,verify).values())
        assert not any(gates([case(delta*999/1000)]*16,verify).values())
assert fraction(dict(last=15552,n=17280))-fraction(dict(last=3264,n=3840))==Fraction(1,20)
row=dict(n=17280,fast=15552,last=15552,time=62208)
probe=dict(length_last=14688,length_changed=864)
assert all(classify(row,row,probe).values())
assert not classify(row|dict(last=15551),row,probe)['task']
assert not classify(row,row|dict(time=62209),probe)['efficient']
assert not classify(row,row,probe|dict(length_last=14689))['content']
assert classify(row,row,probe|dict(length_changed=0))['content'] is None

if (ROOT/'raw/pilot').exists():
    tables=collect('pilot')
    summary,contrasts=summaries(tables)
    assert len(summary)==18 and all(r['n']==1 for r in contrasts)
    for n in (2,9):
        directions = [r for r in tables['directions'] if r['size']==n]
        assert len(directions)==n*(n-1)
        passed = sum(10*r['last']>=9*r['n'] for r in directions)
        final = next(r for r in summary if r['rounds']==10000 and r['size']==n)
        assert final['all_pass']==(passed==len(directions))
        assert final['direction_rate']==passed/len(directions)
        assert final['last']==sum(r['last'] for r in directions)/(1920*n)
        assert (final['other_listener'] is None)==(n==2)
    lines=(ROOT/'raw/pilot/799_2.txt').read_text().splitlines()
    with TemporaryDirectory() as folder:
        test=Path(folder)/'record'
        for field in ('config','contact','point','cuts','experience','eval','peers','replay','end'):
            copy=lines.copy()
            copy.pop(next(i for i,r in enumerate(copy) if r.startswith(field+' ')))
            test.write_text('\n'.join(copy))
            try:
                read_run(test,799,2)
            except ValueError:
                continue
            raise AssertionError(field)
        for n in (2,9):
            test.write_text('\n'.join(lines).replace('contact 0 1 0 0 0 0','contact 0 1 1 0 0 0'))
            try:
                read_run(test,799,n)
            except ValueError:
                continue
            raise AssertionError(n)
print('Thresholds, paired counts, invalid contacts, mixed or missing records OK')
