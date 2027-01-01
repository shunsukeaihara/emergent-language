"""Export every ordinary final trial, including silence and overruns, from --trace-final.

Usage: python3 full_log.py raw/normal128/1201.log raw/normal128/1201.csv
Mode 0 is peer dialogue, mode 1 is self dialogue. Mode 2 is an auxiliary
paired branch, not part of the ordinary evaluation. Coordinates start at (1,1).
"""
import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


def check(condition, context):
    if not condition:
        raise ValueError(context)


@dataclass(frozen=True)
class Turn:
    x: int
    word: str
    ops: str
    y: int
    path: tuple
    full: bool


def dialogue(tokens, side, start, goal, limit, max_message, turns=None):
    """Follow the simulator's choices. The excess choice is logged but not executed."""
    def pos(cell):
        return f'({cell//side+1},{cell%side+1})'

    current, cost, count = start, 0, 0
    transcript = []
    reason = None
    for token in tokens:
        check(reason is None, tokens)
        if token == '.':
            reason = '無発話で終了' if not count else '話者が終了'
            transcript.append(reason)
            continue
        if '!' in token:
            word, excess = token.split('!')
            cost += len(word)
            check(excess in ('a','b') and set(word)<=set('ab')
                  and (len(word)==max_message or cost==limit), tokens)
            reason = '発話長超過' if len(word)==max_message else '時間超過（発話中）'
            transcript.append(f'{word}［{excess} は未送信］')
            continue
        word, actions = token.split(':')
        check(0<len(word)<=max_message and set(word)<=set('ab'),tokens)
        count += 1
        cost += len(word)
        before, moves, path = current, [], []
        for idx,action in enumerate(actions):
            a = int(action)
            arrow = '↑↓←→'[a]
            if cost==limit:
                check(idx==len(actions)-1,tokens)
                reason = '時間超過（操作中）'
                moves.append(f'［{arrow} は未実行］')
                break
            stride = side if a<2 else 1
            value = current//stride%side
            new = min(side-1,max(0,value + (1 if a%2 else -1)))
            current += (new-value)*stride
            cost += 1
            path.append(current)
            moves.append(arrow+pos(current))
        if turns is not None:
            ops = ''.join('↑↓←→'[int(a)] for a in actions[:len(path)])
            turns.append(Turn(before, word, ops, current, tuple(path), reason is None))
        transcript.append(word+' '+(''.join(moves) if moves else '操作なし'))
    check(reason is not None and cost<=limit,tokens)
    success = tokens[-1]=='.' and current==goal
    return [pos(start),pos(goal),pos(current),'成功' if success else '失敗',
            reason,cost,count,' ｜ '.join(transcript),' '.join(tokens)]


def export(source, output, peer=None, own=None):
    check(source.resolve()!=output.resolve(),output)
    actual, expected = defaultdict(Counter), {}
    seen = set()
    output.parent.mkdir(parents=True,exist_ok=True)
    with source.open() as f, NamedTemporaryFile('w',dir=output.parent,delete=False,
                                               encoding='utf-8-sig',newline='') as tmp:
        path = Path(tmp.name)
        try:
            config = f.readline().split()
            check(config[0]=='config' and '--trace-final' in config,source)
            def option(flag):
                return int(config[config.index(flag)+1])
            seed, side = int(config[8]), option('--side')
            limit, maximum = option('--max-time'), option('--max-message')
            bank = option('--eval-bank') if '--eval-bank' in config else 0
            rounds = int(config[-1])
            check(int(config[5])==3 and side in (2,4) and maximum>0 and limit>0,config)
            repeats = 2560//side**4
            writer = csv.writer(tmp)
            writer.writerow(['種','一辺','時間上限','巡数','評価系列','反復','種別','話者','聞き手',
                             '初期一致','出発点','目標','最終位置','成否','終了理由','総T',
                             '完成非空発話数','全対話と操作（行,列）','原記録'])
            finished = False
            for line in f:
                fields = line.split()
                if fields[0]=='trace':
                    k,x,g,i,j,mode = map(int,fields[1:7])
                    if mode==2:
                        continue
                    key = (k,x,g,i,mode)
                    check(mode in (0,1) and 0<=i<3 and j==(i+1+k%2)%3 and
                          0<=k<repeats and 0<=x<side**2 and 0<=g<side**2 and key not in seen,key)
                    seen.add(key)
                    record = own if mode else peer
                    turns = [] if record is not None and x!=g else None
                    values = dialogue(fields[7:],side,x,g,limit,maximum,turns)
                    if turns is not None:
                        record(i,i if mode else j,k,x,g,turns,values)
                    writer.writerow([seed,side,limit,rounds,bank,k,'自己' if mode else '他者',
                                     i,i if mode else j,int(x==g),*values])
                    v = actual[int(x==g),mode,i,j]
                    v['n']+=1
                    v['last']+=values[3]=='成功'
                    v['time']+=values[5]
                    v['silent']+=values[4]=='無発話で終了'
                    v['message']+=values[4]=='発話長超過'
                    v['timeout']+=values[4].startswith('時間超過')
                elif fields[0]=='eval' and seen:
                    key = tuple(map(int,fields[1:5]))
                    check(key not in expected,key)
                    expected[key] = tuple(int(fields[k]) for k in (5,7,9,10,16,17))
                elif fields[:2]==['end','curve']:
                    finished = True
            check(finished and len(seen)==15360 and actual.keys()==expected.keys(),source)
            for key,v in actual.items():
                check(tuple(v[k] for k in ('n','last','time','silent','message','timeout'))
                      ==expected[key],(key,v,expected[key]))
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    path.replace(output)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    export(args.source,args.output)
