"""Read and validate the fixed cohort and saved evaluation records."""
import csv
import hashlib
import sys
from collections import Counter
from itertools import permutations, product
from pathlib import Path

V2 = Path('../v2.0')
sys.path.insert(0, str(V2))
from factorial import METHODS, SETTINGS, CONTRASTS
from summarize import FIELDS, require, write
from summarize_curves import LIMITS, EXPERIENCE_FLAGS

RAW = Path('raw')
MODES = {'normal': ('normal', 0), 'first': ('first', 0), 'later': ('later', 0),
         'all': ('all', 0), 'length': ('all', 1)}
COUNTS = FIELDS + 'message_cut dialogue_cut utterances recovered eligible changed missing no_alternative'.split()
BRANCHES = ('other', 'self')


def cohort():
    with (V2/'exchange_runs.csv').open() as src:
        keys = [(r['condition'], r['model'], int(r['seed'])) for r in csv.DictReader(src)]
    expected = {(c,m,s) for c,m,s in product(SETTINGS, METHODS, range(100,104))
                if (m,s) != ('rnn_independent_none',103)}
    require(len(keys) == len(expected) == 138 and set(keys) == expected, 'exchange_runs')
    with (V2/'factorial_runs.csv').open() as src:
        rows = [r for r in csv.DictReader(src) if r['paired']=='1' and r['rounds']=='10000']
    ref = {(r['condition'],r['model'],int(r['seed'])):r for r in rows}
    require(len(rows) == 138 and set(ref) == expected, 'factorial_runs')
    return {key:ref[key] for key in keys}


def source(key):
    c,m,s = key
    n,d,a = SETTINGS[c]
    return V2/'raw/exchange'/f'{m}_1_{n}_{d}_{a}_{s}.txt'


def saved(key, mode):
    return RAW/mode/('_'.join(map(str,key))+'.txt')


def read(key, mode, ref):
    path = saved(key, mode)
    src = source(key)
    n = SETTINGS[key[0]][0]
    site,same = MODES[mode]
    lines = iter(path.read_text().splitlines())
    require(next(lines).split() == ['config','--weights',str(src),'--site',site,
                                   '--same-length',str(same),'--eval-seed',str(key[2])], path)
    counts = {(a,b):Counter() for a,b in product((0,1), BRANCHES)}
    for (a,b),(i,j) in product(product(range(2),repeat=2), permutations(range(n),2)):
        tag,*data = next(lines).split()
        require(tag == 'result' and list(map(int,data[:4])) == [a,b,i,j], path)
        v = dict(zip(COUNTS,map(int,data[4:]),strict=True))
        require(min(v.values()) >= 0 and v['n'] == (640 if a else 1920)//(n-1),path)
        require(v['fast'] <= v['last'] <= v['n'] and v['first'] <= v['n'] and
                v['last'] + v['message_cut'] + v['dialogue_cut'] <= v['n'] and
                v['recovered'] <= min(v['last'],v['n']-v['first']) and
                v['time'] <= 64*v['n'] and v['changed']+v['missing']+v['no_alternative']
                <= v['eligible'], path)
        counts[a,BRANCHES[b]].update(v)
    tag,inputs,rows,cpu = next(lines).split()
    require(tag=='complete' and int(inputs)==1920*n and int(rows)==4*n*(n-1)
            and 0 < int(cpu) <= 900e9 and not list(lines),path)
    if mode == 'normal':
        for branch in BRANCHES:
            v = counts[0,branch]
            require(v['n']==int(ref['per_branch']) and not v['eligible'],key)
            for metric in ('first','last','fast','cut'):
                value = v[metric] if metric!='cut' else v['message_cut']+v['dialogue_cut']
                require(value/v['n']==float(ref[branch+'_'+metric]),(key,branch,metric))
    return counts, int(cpu)


def manifest():
    for key in cohort():
        src = source(key)
        with src.open() as f:
            require(f.readline().split() == ['config',*src.stem.split('_'),*LIMITS,
                    *EXPERIENCE_FLAGS,'--exchange-final','256','--curve','10000'],src)
        require(not src.with_suffix('.txt.err').read_text().strip(),src)
        print('_'.join(map(str,key)),src,key[2],hashlib.sha256(src.read_bytes()).hexdigest())


if __name__ == '__main__':
    if sys.argv[1:] == ['manifest']:
        manifest()
    elif sys.argv[1:] == ['verify']:
        runs = cohort()
        for key,ref in runs.items():
            read(key,'normal',ref)
        print(f'{len(runs)} normal runs match all inputs, eval rows and factorial rates')
    else:
        raise SystemExit('manifest | verify')
