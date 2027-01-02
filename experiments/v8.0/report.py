"""Snapshot actual progress without treating unfinished populations as completed."""
from status import Path, read, scores, passed, status
from statistics import mean
import csv
import json


def report(root):
    ledger=[]
    curve=[]
    for idx,row in enumerate((root/'plan').read_text().splitlines(),1):
        seed,n,role,x,critic,clip=map(int,row.split())
        base=root/str(idx)
        state,end,_=status(base)
        reached=0
        cost=0
        evaluation=0
        choices=0
        clips=0
        best=0
        low=1
        for t in range(5000,end+1,5000):
            for name in (str(t),f'confirm-{t}',f'analyze-{t}'):
                if not (base/f'{name}.txt').exists():
                    continue
                lines,ev=read(base,name)
                wins=[v[1] for (i,j,m),v in sorted(ev.items()) if not m]
                matched=sum(v[1] for (i,j,m),v in ev.items() if m)
                cpu=float(lines[1].split()[3]) if lines[1].startswith('train') else 0
                cost+=cpu
                evaluation+=float(lines[-1].split()[1])-cpu
                signals=[line.split() for line in lines if line.startswith('signal')]
                choices+=sum(int(v[3]) for v in signals)
                clips+=sum(int(v[-1]) for v in signals)
                if name.startswith('confirm') and passed(wins):
                    reached=t
                if name.isnumeric():
                    if reached:
                        low=min(low,mean(wins)/1200)
                    else:
                        best=mean(wins)/1200
                curve.append(dict(id=idx,label=name,wins=sum(wins),total=1200*len(wins),
                                  minimum=min(wins),passed=sum(w>=1176 for w in wins),
                                  directions=len(wins),matched=matched,matchedTotal=80*len(wins),
                                  trainCPU=cpu,cumulativeChoices=choices,cumulativeClipped=clips))
        if end==0 and not (base/'history').exists():
            state='pending'
        if (base/f'{end}.stop').exists():
            state='stopped'
        ledger.append(dict(id=idx,seed=seed,n=n,role=role,x=x,critic=critic,clip=clip,
                           state=state,step=end,reached=reached,dialogues=16*n*end,
                           perDirection=16*end//(n-1),choices=choices,clips=clips,trainCPU=cost,
                           evalCPU=evaluation,drop=max(0,best-low) if reached else ''))
    for name,data in [('ledger',ledger),('curve',curve)]:
        if data:
            with (root/f'{name}.csv').open('w') as file:
                writer=csv.DictWriter(file,data[0],lineterminator='\n')
                writer.writeheader()
                writer.writerows(data)
    for row in ledger:
        if row['state']!='pending':
            print(row['id'],row['step'],row['state'],row['reached'],round(row['trainCPU']),row['clips'])


if __name__=='__main__':
    report(Path('raw'))
