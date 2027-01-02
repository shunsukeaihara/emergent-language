"""Read completed interval records only."""
from pathlib import Path
import sys,struct,math,csv
sys.path.append('../v6.0')
from audit import read,status
from self_eval import load

root=Path('raw')


def intervals(i):
    base=root/str(i)
    prev=None
    for path in sorted(base.glob('[0-9]*.txt'),key=lambda p:int(p.stem)):
        step=int(path.stem)
        lines=path.read_text().splitlines()
        bank=step//5000
        scores=read(root,i,step,step,bank+2*(bank>=2046))[0]
        parts=[line.split()[1:] for line in lines]
        train,pred=parts[1:3]
        success,fail,cut=[list(map(float,r)) for r in parts[3:6]]
        assert sum(x[0] for x in (success,fail,cut))==240000*(i>2)
        with path.with_suffix('.bin').open('rb') as f:
            assert f.readline().decode().strip()==lines[0].rsplit(' ',1)[0]
            cells=[struct.unpack('284d',f.read(284*8))[64:108] for _ in range(3)]
        delta=max(math.dist(a,b) for a,b in zip(prev,cells)) if prev else None
        prev=cells
        solo=load(base,step)
        valid=[(g,s) for (j,x,g),(_,s,_,_) in solo.items() if x!=g]
        yield dict(id=i,step=step,wins=sum(scores),worst=min(scores),selfWins=sum(s[g] for g,s in valid),
            selfCut=sum(s[None] for g,s in valid),train=train[0],pairs=train[1],pg=train[2],local=train[3],
            motor=train[4],speech=train[5],selfPG=train[6],selfMotor=train[7],aux=pred[0],
            selfSuccess=int(success[0]),selfFail=int(fail[0]),unfinished=int(cut[0]),
            nonzero=int(success[2]+fail[2]),successLoss=success[1],failLoss=fail[1],
            stop=int(parts[7][1])/max(1,int(parts[7][0])),actionConfidence=parts[7][-1],
            maxCellChange=delta,seconds=float(parts[-1][0]))


if __name__=='__main__':
    rows=[]
    for i in range(1,17):
        a=list(intervals(i))
        if a:
            print(i,status(root,i)[0],len(a)*5,'k',[(v['wins'],v['worst'],v['selfWins']) for v in a[-4:]])
            rows.extend(a)
    if '--save' in sys.argv:
        with open('curve.csv','w') as f:
            w=csv.DictWriter(f,rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
