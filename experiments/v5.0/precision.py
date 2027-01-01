"""Read one completed evaluation per saved segment. No training is launched here."""
import sys
from pathlib import Path
from statistics import mean
from readings import COLUMNS, require, write


def outcome(rows):
    if len(rows)>=3:
        recent = rows[-3:]
        scores = [r['success'] for r in recent]
        if min(scores)>=90 and max(scores)-min(scores)<=2+1e-10 and all(
                mean(r[p] for r in recent)>=90 for p in ('01','02','10','12','20','21')):
            return 'reached'
    if len(rows)<8:
        return 'continue'
    keys = ('success','first','worst')
    series = [r['success'] for r in rows[-5:]]
    if max(series)-min(series)<=5 and all(
            rows[j][k]-rows[j-2][k]<2 for k in keys for j in (-3,-1)):
        return 'plateau'
    if all(mean(r[k] for r in rows[-4:])-mean(r[k] for r in rows[-8:-4])<2 for k in keys):
        return 'unstable'
    return 'continue'


def read(path,step,holdout=False,reader="independent",seed=1199,limit=64):
    lines = path.read_text().splitlines()
    bank = 2047 if holdout else step//5000
    config = (f'config rnn {reader} none 1 3 1 0 {seed} --side 4 --max-message 16 '
              f'--max-time {limit} --counts --balanced-partners --streams trial --reinstruct 1 '
              f'--eval-bank {bank}')
    start = step if holdout else step-5000
    if start:
        config += f' --grid-resume {start}.state'
    if not holdout:
        config += f' --grid-save {step}.state'
    require(lines[0]==config+f' --curve {step}' and lines[-1].startswith('end curve '),path)
    if start:
        require(lines[1]==f'resumed {start}',path)
    point, = [l.split() for l in lines if l.startswith('point ')]
    n = (step-start)*48
    require(point[1:3]==[str(step),str(n)],path)
    pairs = {}
    totals = dict.fromkeys(COLUMNS,0)
    for l in lines:
        if l.startswith('eval 0 0 '):
            fields = l.split()
            row = dict(zip(COLUMNS,map(int,fields[5:]),strict=True))
            require(row['n']==1200 and 0<=row['last']<=1200 and min(row.values())>=0,path)
            pairs[fields[3]+fields[4]]=row['last']/12
            for k in totals:
                totals[k]+=row[k]
    require(set(pairs)=={'01','02','10','12','20','21'} and totals['n']==7200,path)
    return dict(rounds=step,bank=bank,success=totals['last']/72,first=totals['first']/72,
                silent=totals['silent']/72,timeout=totals['dialogue_cuts']/72,
                worst=min(pairs.values()),**pairs,time=int(point[3]),trials=n,wins=int(point[4]),
                reward=float(point[8])/n if n else None,writes=int(point[11]),
                grad_rms=(float(point[12])*16/n)**.5 if n else None,
                update_rms=(float(point[13])*16/n)**.5 if n else None,
                cpu_s=int(lines[-1].split()[-1])/1e9)


def summarize(folder,reader,seed,limit):
    rows = []
    for i,path in enumerate(sorted(folder.glob('[0-9]*.txt'),key=lambda p:int(p.stem)),1):
        require(int(path.stem)==i*5000 and outcome(rows)=='continue',path)
        rows.append(read(path,i*5000,False,reader,seed,limit))
    result = outcome(rows)
    if (folder/'holdout.txt').exists():
        require(result=='reached','premature holdout')
        rows.append(read(folder/'holdout.txt',len(rows)*5000,True,reader,seed,limit))
        result = 'confirmed' if rows[-1]['worst']>=90 else 'unconfirmed'
    return rows,result


if __name__=='__main__':
    root = Path(__file__).resolve().parent
    if len(sys.argv)==1:
        rows,result = summarize(root/'raw/precision','independent',1199,64)
        output = root/'precision_runs.csv'
    else:
        reader,seed,limit = sys.argv[1:]
        folder = root/'raw/readers'/f'{reader}-{seed}-{limit}'
        rows,result = summarize(folder,reader,int(seed),int(limit))
        output = folder/'runs.csv'
    if rows:
        write(output,rows)
    print(len(rows)*5000,result)
