"""Check vocabulary, repeated visits, partial turns and complete trace parsing."""
from csv import DictReader
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_readers import (CONTEXTS, PEOPLE, Trial, agreement, describe, first_loop,
                             loop_exit, matched_stops, mode, pool)
from full_log import dialogue


def trial(i, k, x, g, tokens, limit=128):
    turns = []
    result = dialogue(tokens.split(), 4, x, g, limit, 16, turns)
    return Trial(i, (i+1+k%2)%3, k, x, g, turns, result)


a = trial(0,0,0,1, 'a:3 .')
b = trial(0,1,0,1, 'a:313', limit=3)
c = trial(1,0,0,1, 'a: a: b:3 .')
d = trial(2,0,0,1, 'b:31 a:0 .')
e = trial(1,1,0,1, 'b:1 a:0 b:1 a:0 b:3 .')
f = trial(2,1,0,1, '.')
g = trial(0,2,0,1, 'bb!b', limit=2)
assert not b.turns[-1].full and b.turns[-1].ops == '→↓'
assert b.turns[-1].path == (1,5)
assert not g.hit and not g.turns
assert first_loop(c.turns)==(0,1) and loop_exit(c.turns,0,1)=='word_change'
assert first_loop(e.turns)==(0,2) and loop_exit(e.turns,0,2)=='same_words'
assert not first_loop(e.turns[:3])
with TemporaryDirectory() as tmp:
    stats,words = describe([a,b,c,d,e,f,g],Path(tmp))
    assert stats['hit']==4 and stats['timeout']==2 and stats['silent']==1
    assert stats['hit_loops']==2 and stats['hit_exit_same']==1
    assert stats['hit_pass']==1 and stats['miss_pass']==1
    with (Path(tmp)/'patterns.csv').open() as f:
        groups = [r for r in DictReader(f) if r['axis']=='trajectory']
    assert sum(int(r['n']) for r in groups)==7
    assert sum(int(r['success']) for r in groups)==4

assert pool([{'a':20},{'b':1}])==({'a':.5,'b':.5},0)
assert pool([{'a':1}])==({'a':1.},None)
assert mode({'a':.5,'b':.5}) is None
assert pool([{'a':1,'b':1},{'a':1}])[1]==.5


def corpus(code):
    return [trial(i,k,x,g,code(i,x,g)+': .') for i in PEOPLE
            for x,g in CONTEXTS for k in (0,1)]


people,pairs,hearing = agreement(corpus(lambda i,x,g:'a'))
assert all(p['within']==100 and p['distinct']==0 and p['comparable']==16 for p in people)
assert matched_stops(1,{'r':hearing})==[]
test = matched_stops(1,{'r':hearing,'s':{k:v for k,v in hearing.items() if k!=(1,0,'a')}})
assert len(test)==30 and all(r['x']!=0 and r['within']==r['between']==100 for r in test)
assert all(p['heard_own_repeated']==48 and p['own_matches']==0 for p in people)
assert all(p['same_goal']==p['other_goal']==p['stop_agreement']==100 for p in pairs)
people,pairs,hearing = agreement(corpus(lambda i,x,g:'a'*(g+1)))
assert all(p['within']==100 and p['distinct']==p['comparable']==16 for p in people)
assert all(p['same_goal']==100 and p['other_goal']==0 for p in pairs)
people,pairs,hearing = agreement(corpus(lambda i,x,g:'a'*(i+1)))
# Each pair of listeners hears the third speaker, even with disjoint speaker lexicons.
assert all(p['same_goal']==0 and p['heard_common']==16 and p['stop_agreement']==100 for p in pairs)
assert all(p['heard_own']==0 for p in people)
people,_,_ = agreement([trial(i,k,0,1,'a:3 .') for i in PEOPLE for k in (0,1)])
assert all(p['heard_own_repeated']==p['own_matches']==1 for p in people)
people,pairs,hearing = agreement([a])
assert all(p['heard_common']==0 and p['stop_agreement'] is None for p in pairs)
print('Repeated visits, incomplete turns, loops, agreement, coverage and discrimination OK')
