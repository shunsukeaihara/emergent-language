"""Summarize the two paired 4x4 reader runs from saved ordinary evaluations.

Run with python3 compare_readers.py in experiments/v5.0. No simulation here.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, groupby, product
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from full_log import export, check
from precision import summarize
from readings import ROOT, write

CELLS = range(16)
PEOPLE = range(3)
CONTEXTS = [(x, g) for x, g in product(CELLS, repeat=2) if x != g]
PAIRS = list(combinations(PEOPLE, 2))


def distance(x, y):
    return abs(x//4-y//4) + abs(x%4-y%4)


def direction(x, y):
    return (('↑' if y//4 < x//4 else '↓' if y//4 > x//4 else '') +
            ('←' if y%4 < x%4 else '→' if y%4 > x%4 else '')) or '・'


def compress(items):
    return ' '.join(v for v, _ in groupby(items)) or '∅'


def first_loop(turns):
    """Earliest two consecutive, identical closed walks, including stationary ones."""
    for start in range(len(turns)):
        for period in range(1, (len(turns)-start)//2+1):
            mid = start + period
            if turns[start:mid] == turns[mid:mid+period]:
                return start, period
    return None


def loop_exit(turns, start, period):
    changed = False
    for k in range(start+2*period, len(turns)):
        prev = turns[start+(k-start)%period]
        changed |= prev.word != turns[k].word
        if turns[k].y != prev.y:
            return 'word_change' if changed else 'same_words'
    return 'no_divergence'


@dataclass
class Trial:
    i: int
    j: int
    k: int
    x: int
    g: int
    turns: list
    values: list

    @property
    def hit(self):
        return self.values[3] == '成功'

    @property
    def uid(self):
        return f'{self.i}-{self.j}_{self.x:02}-{self.g:02}_{self.k}'


def load(folder, reader, seed, limit=128, own=None):
    rows, status = summarize(folder, reader, seed, limit)
    check(status in ('confirmed','unconfirmed','plateau','unstable'), (folder,status))
    step, bank = rows[-1]['rounds'], rows[-1]['bank']
    end = 'holdout' if bank == 2047 else str(step)
    source = folder/'trace.log'
    lines = source.read_text().splitlines()
    check(lines[0] == f'config rnn {reader} none 1 3 1 0 {seed} --side 4 --max-message 16 '
          f'--max-time {limit} --counts --balanced-partners --streams trial --reinstruct 1 '
          f'--eval-bank {bank} --grid-resume {step}.state --trace-final --curve {step}', source)
    check(lines[1] == f'resumed {step}', source)
    expected = (folder/(end+'.txt')).read_text().splitlines()
    ev = [line for line in lines if line.startswith('eval ')]
    check(len(ev) == 24 and ev == [s for s in expected if s.startswith('eval ')], source)
    trials = []
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)/'check.csv'
        # The ordinary self evaluation is already in the file. Keep it separate
        # from the prespecified peer sample and exclude the auxiliary replay.
        def record_self(*args):
            own.append(Trial(*args))
        export(source, dest, lambda *args: trials.append(Trial(*args)),
               record_self if own is not None and status=='confirmed' else None)
        check(dest.read_bytes() == (folder/f'{seed}.csv').read_bytes(), source)
    check(len(trials) == 7200 and sum(r.hit for r in trials) == round(rows[-1]['success']*72), source)
    if own is not None and status=='confirmed':
        check(len(own)==7200 and all(t.i==t.j for t in own),source)
    return rows, status, trials


def normalize(counter):
    n = sum(counter.values())
    return {k: v/n for k, v in counter.items()}


def overlap(a, b):
    return sum(v*b.get(w, 0) for w, v in a.items())


def pool(samples):
    """One normalized distribution per dialogue. Never pair a trial with itself."""
    total = Counter()
    diagonal = 0.
    for counts in samples:
        p = normalize(counts)
        total.update(p)
        diagonal += overlap(p, p)
    n = len(samples)
    within = (overlap(total, total)-diagonal)/(n*(n-1)) if n > 1 else None
    return normalize(total), within


def mode(p):
    if not p:
        return None
    top = max(p.values())
    best = [w for w, v in p.items() if abs(v-top) < 1e-12]
    return best[0] if len(best) == 1 else None


def percent(values):
    values = list(values)
    return 100*mean(values) if values else None


def agreement(trials, folder=None):
    # Repeated visits to a state in one dialogue give that dialogue one vote.
    speech, stop, reached = defaultdict(list), defaultdict(list), defaultdict(Counter)
    for r in trials:
        words, ends = defaultdict(Counter), defaultdict(Counter)
        for t in r.turns:
            if t.x == r.g:
                continue
            words[r.i,t.x,r.g][t.word] += 1
            if t.full:
                ends[r.j,t.x,t.word][t.y] += 1
                reached[r.i,t.x,r.g]['n'] += 1
                reached[r.i,t.x,r.g]['target'] += t.y == r.g
        for key, counts in words.items():
            speech[key].append(counts)
        for key, counts in ends.items():
            stop[key].append(counts)
    speaking = {key:pool(v) for key,v in speech.items()}
    hearing = {key:pool(v) for key,v in stop.items()}
    # Pair the same individual's two observed roles, never a self-play trial.
    detail = []
    for x,g in CONTEXTS:
        row = dict(x=x, goal=g, adjacent=int(distance(x,g)==1), direction=direction(x,g))
        for i in PEOPLE:
            key = i,x,g
            p = speaking.get(key,({},None))[0]
            word = mode(p)
            heard = i,x,word
            row[f'word{i}'] = word
            row[f'dialogues{i}'] = len(speech.get(key,()))
            row[f'distribution{i}'] = ' '.join(f'{w}={v:.5f}' for w,v in sorted(p.items()))
            row[f'completed{i}'] = reached[key]['n']
            row[f'at_goal{i}'] = reached[key]['target']
            row[f'heard{i}'] = len(stop.get(heard,()))
            row[f'response{i}'] = mode(hearing.get(heard,({},None))[0])
        detail.append(row)
    if folder is not None:
        write(folder/'contexts.csv',detail)
    individuals, pairs = [], []
    for i in PEOPLE:
        situations = {(x,g):speaking[i,x,g] for x,g in CONTEXTS if (i,x,g) in speaking}
        within = [a for p,a in situations.values() if a is not None]
        distinct = comparable = 0
        for x in CELLS:
            goals = [g for g in CELLS if distance(x,g)==1]
            top = [mode(situations.get((x,g),({},None))[0]) for g in goals]
            if None not in top:
                comparable += 1
                distinct += len(set(top)) == len(top)
        adjacent = sum((v for (s,x,g),v in reached.items() if s == i and distance(x,g)==1), Counter())
        own = [r for r in detail if r['adjacent'] and r[f'word{i}'] is not None]
        repeated = [r for r in own if r[f'heard{i}'] >= 2]
        individuals.append(dict(speaker=i, contexts=len(situations), repeated_contexts=len(within),
                                within=percent(within), unique_word=sum(len(p)==1 for p,a in situations.values()),
                                distinct=distinct, comparable=comparable,
                                adjacent_responses=adjacent['n'], adjacent_hits=adjacent['target'],
                                own_modal=len(own), heard_own=sum(r[f'heard{i}']>0 for r in own),
                                heard_own_repeated=len(repeated),
                                own_matches=sum(r[f'response{i}']==r['goal'] for r in repeated)))
    for i,j in PAIRS:
        same, different, shared_modes = [], [], 0
        for x,g in CONTEXTS:
            if (i,x,g) not in speaking or (j,x,g) not in speaking:
                continue
            a,b = speaking[i,x,g][0], speaking[j,x,g][0]
            same.append(overlap(a,b))
            shared_modes += mode(a) is not None and mode(a)==mode(b)
            for h in CELLS:
                if h in (x,g) or (i,x,h) not in speaking or (j,x,h) not in speaking:
                    continue
                different.append(overlap(a, speaking[j,x,h][0]))
        keys = {(x,w) for k,x,w in hearing if k in (i,j)}
        common = sorted((x,w) for x,w in keys if (i,x,w) in hearing and (j,x,w) in hearing)
        stops = [overlap(hearing[i,x,w][0], hearing[j,x,w][0]) for x,w in common]
        repeated = [(x,w) for x,w in common if all(hearing[k,x,w][1] is not None for k in (i,j))]
        within_stop = percent(hearing[k,x,w][1] for x,w in repeated for k in (i,j))
        between_stop = percent(overlap(hearing[i,x,w][0], hearing[j,x,w][0]) for x,w in repeated)
        pairs.append(dict(pair=f'{i}{j}', contexts=len(same), shared_modes=shared_modes,
                          same_goal=percent(same), other_goal=percent(different),
                          comparable_goals=len(different), heard_union=len(keys),
                          heard_common=len(common), stop_agreement=percent(stops),
                          heard_repeated=len(repeated), stop_within=within_stop, stop_between=between_stop))
    return individuals, pairs, hearing


def matched_stops(seed, readers):
    """Compare listeners on identical locations and strings in two confirmed runs."""
    if len(readers) != 2:
        return []
    repeated = [{(x,w) for (k,x,w),(_,rate) in data.items() if k==i and rate is not None}
                for data in readers.values() for i in PEOPLE]
    common = set.intersection(*repeated)
    rows = []
    for reader,data in readers.items():
        for x,w in sorted(common):
            positions = [mode(data[i,x,w][0]) for i in PEOPLE]
            within = percent(data[i,x,w][1] for i in PEOPLE)
            between = percent(overlap(data[i,x,w][0],data[j,x,w][0]) for i,j in PAIRS)
            rows.append(dict(seed=seed,reader=reader,x=x,word=w,
                             within=within,between=between,
                             stop0=positions[0],stop1=positions[1],stop2=positions[2]))
    return rows


def describe(trials, folder):
    """Keep the paths in the ignored run directory. Return only aggregate counts."""
    paths, events = [], []
    vocab, forms, errors = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for r in trials:
        complete = [t for t in r.turns if t.full]
        stops = [r.x]+[t.y for t in complete]
        loop = first_loop(complete)
        escape = loop_exit(complete,*loop) if loop else ''
        passed = sum(r.g in t.path and (not t.full or t.y!=r.g) for t in r.turns)
        reason = r.values[4] if not r.hit else '成功'
        success = int(r.hit)
        word_seq = compress(t.word for t in r.turns)
        route = compress(t.word+direction(t.x,t.y) for t in complete)
        revisit = len(stops)-len(set(stops))
        trajectory = 'loop' if loop else 'return' if revisit else 'no_return'
        usage = 'none' if not r.turns else 'changed' if ' ' in word_seq else 'one_word'
        paths.append(dict(uid=r.uid, speaker=r.i, listener=r.j, start=r.x, goal=r.g,
                          final=r.values[2], reason=reason, cost=r.values[5],
                          n=len(r.turns), complete=len(complete), words=word_seq, route=route,
                          stops=' '.join(map(str,stops)), revisit=revisit,
                          trajectory=trajectory, usage=usage,
                          loop_start=loop[0]+1 if loop else 0, period=loop[1] if loop else 0,
                          escape=escape, crossed=passed, goal_stops=stops.count(r.g),
                          shortest=int(r.hit and sum(len(t.ops) for t in complete)==distance(r.x,r.g)),
                          transcript=r.values[7]))
        for axis, seq in (('words',word_seq),('route',route),('trajectory',trajectory+' '+usage)):
            c = forms[axis,seq]
            c['n'] += 1
            c['success'] += success
            c['loops'] += int(bool(loop))
            c.setdefault('example',r.uid)
        if not r.hit:
            errors[r.i,r.j,r.g,reason]['n'] += 1
            errors[r.i,r.j,r.g,reason]['crossed'] += passed>0
            errors[r.i,r.j,r.g,reason]['loop'] += bool(loop)
        seen = set()
        for k,t in enumerate(r.turns):
            next_word = r.turns[k+1].word if k+1<len(r.turns) else reason
            events.append(dict(uid=r.uid, turn=k+1, speaker=r.i, listener=r.j,
                               x=t.x, goal=r.g, rel=direction(t.x,r.g), word=t.word,
                               ops=t.ops, y=t.y, full=int(t.full), next=next_word, hit=success))
            c = vocab[r.i,t.word]
            c['n'] += 1
            c['dialogues'] += t.word not in seen
            c['failures'] += t.word not in seen and not r.hit
            seen.add(t.word)
            if t.full:
                c['complete'] += 1
                c['closer'] += distance(t.y,r.g)<distance(t.x,r.g)
                c['same_position'] += t.y==t.x
                c['at_goal'] += t.y==r.g
                c['next_same'] += next_word==t.word
    write(folder/'paths.csv',paths)
    if events:
        write(folder/'events.csv',events)
    write(folder/'patterns.csv',[dict(axis=a,pattern=p,**c) for (a,p),c in
                                sorted(forms.items(),key=lambda z:-z[1]['n'])])
    if errors:
        write(folder/'failures.csv',[dict(speaker=i,listener=j,goal=g,reason=r,**c)
              for (i,j,g,r),c in sorted(errors.items(),key=lambda z:-z[1]['n'])])
    fields = 'n dialogues failures complete closer same_position at_goal next_same'.split()
    words = [dict(speaker=i,word=w,**{k:c[k] for k in fields}) for (i,w),c in
             sorted(vocab.items(),key=lambda z:(z[0][0],-z[1]['n']))]
    successes = [p for p in paths if p['reason']=='成功']
    failures = [p for p in paths if p['reason']!='成功']
    stats = dict(n=len(paths), hit=len(successes), silent=sum(p['reason']=='無発話で終了' for p in failures),
                 wrong=sum(p['reason']=='話者が終了' for p in failures),
                 timeout=sum(p['reason'].startswith('時間超過') for p in failures),
                 overlength=sum(p['reason']=='発話長超過' for p in failures),
                 sent=len(events), complete=sum(p['complete'] for p in paths),
                 median_sent=median(p['n'] for p in successes) if successes else None,
                 shortest=sum(p['shortest'] for p in successes),
                 hit_loops=sum(p['period']>0 for p in successes),
                 hit_exit_same=sum(p['escape']=='same_words' for p in successes),
                 miss_loops=sum(p['period']>0 for p in failures),
                 hit_pass=sum(p['crossed']>0 for p in successes),
                 miss_pass=sum(p['crossed']>0 for p in failures),
                 miss_after_stop=sum(p['goal_stops']>0 for p in failures))
    check(sum(stats[k] for k in ('hit','silent','wrong','timeout','overlength'))==len(paths),folder)
    return stats, words


def collect():
    runs, totals, speakers, pairs, words = [], [], [], [], []
    confirmed = defaultdict(dict)
    for seed,reader in product((1201,1202), ('independent','map')):
        folder = ROOT/'raw/readers'/f'{reader}-{seed}-128'
        own = []
        rows, status, trials = load(folder,reader,seed,own=own)
        cfg = dict(seed=seed,reader=reader)
        runs.extend(dict(**cfg,**r) for r in rows)
        cfg.update(rounds=rows[-1]['rounds'],bank=rows[-1]['bank'],status=status)
        for mode, group, dest in (('peer',trials,folder),('self',own,folder/'self')):
            if not group:
                continue
            dest.mkdir(exist_ok=True)
            summary, vocab = describe(group,dest)
            totals.append(dict(**cfg,mode=mode,**summary))
            words.extend(dict(**cfg,mode=mode,**v) for v in vocab)
            print(cfg,mode,summary)
        people, comparison, hearing = agreement(trials,folder)
        if status=='confirmed':
            confirmed[seed][reader] = hearing
        speakers.extend(dict(**cfg,**p) for p in people)
        pairs.extend(dict(**cfg,**p) for p in comparison)
    matched = [r for seed,readers in confirmed.items() for r in matched_stops(seed,readers)]
    if matched:
        write(ROOT/'reader_matched.csv',matched)
    for name,table in [('runs',runs),('totals',totals),('speakers',speakers),
                       ('pairs',pairs),('words',words)]:
        write(ROOT/f'reader_{name}.csv',table)


if __name__=='__main__':
    collect()
