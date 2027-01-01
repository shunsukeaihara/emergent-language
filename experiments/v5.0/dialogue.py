"""Analyse unmodified dialogues. A response ends after the last operation of its turn."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
from readings import write,require

root = Path(__file__).resolve().parent
rows = defaultdict(Counter)
silent = Counter()
wrong = Counter()
first = defaultdict(Counter)
examples = {}
for line in (root/'raw/precision/normal.log').read_text().splitlines():
    _,k,x,g,i,j,mode,*parts = line.split()
    k,x,g,i,j = map(int,(k,x,g,i,j))
    require(mode=='0' and x!=g and i!=j,line)
    pair = str(i)+str(j)
    v = rows[pair]
    v['n']+=1
    if parts==['.']:
        v['silent']+=1
        silent[i,x,g]+=1
        continue
    first[pair][parts[0].split(':')[0]]+=1
    ended = parts[-1]=='.'
    state = x
    hit = False
    time = 0
    for t,token in enumerate(parts):
        if token=='.' or '!' in token:
            break
        word,actions = token.split(':')
        time+=len(word)
        if t and word==parts[t-1].split(':')[0]:
            v['repeat']+=1
        for action in actions:
            if time==64:
                break
            a = int(action)
            stride = 4 if a<2 else 1
            z = state//stride%4
            state += stride*(min(3,max(0,z+(1 if a%2 else -1)))-z)
            time+=1
            v['moves']+=1
        hit |= state==g
        v['messages']+=1
    result = 'timeout' if not ended else 'success' if state==g else 'wrong'
    v[result]+=1
    if ended and state!=g:
        v['wrong_after_hit']+=hit
        wrong[i,state,g]+=1
    examples.setdefault((pair,result),line)
with (root/'precision_runs.csv').open() as f:
    final = list(csv.DictReader(f))[-1]
output = []
for pair,v in sorted(rows.items()):
    require(v['n']==1200 and v['success']==round(float(final[pair])*12),pair)
    output.append(dict(speaker=pair[0],listener=pair[1],**{k:v[k] for k in
        'n success silent timeout wrong wrong_after_hit messages moves repeat'.split()},
        top=' '.join(f'{w}={n}' for w,n in first[pair].most_common(3))))
write(root/'precision_dialogue.csv',output)
print(sum(rows.values(),Counter()))
print('Silent by speaker, start and goal',silent)
for pair in rows:
    if (pair,'wrong') in examples:
        print(examples[pair,'wrong'])
print('Wrong stops',wrong)

patterns = [dict(speaker=i,current=x,goal=g,silent=silent[i,x,g],after_response=wrong[i,x,g])
            for i,x,g in sorted(silent.keys()|wrong.keys())]
write(root/'precision_stops.csv',patterns)
print('All stops in silent contexts:',sum(r['silent']+r['after_response'] for r in patterns if r['silent']))
