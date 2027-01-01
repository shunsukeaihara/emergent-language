"""Synthetic records only. No verification populations are used here."""
from summary import checks, decisions, decline, gates, describe, measures, outcomes, wilson
from readings import speaker, listener, stop_distributions


def communication():
    # Three goals share a signal, use its length, or use three distinct words.
    p = [[int(j==w) for j in range(6)] for w in (0,2,3)]
    assert speaker([p[0]]*3) == (1,1/3,1/3)
    assert speaker([p[0],p[1],p[1]]) == (1,2/3,2/3)
    assert speaker(p) == (1,1,2/3)
    assert speaker([[0]*6]*3) == (0,0,0)
    def responses(states):
        return [[int(i==state+1) for i in range(5)] for state in states]
    for states,n in [([1]*6,1),([1,1,2,2,2,2],2),([1,2,3,1,2,3],3),([-1]*6,0)]:
        assert listener([responses(states)]*2,0,1)==n/3
    # Selecting and evaluating on the same half would incorrectly score 1.
    assert listener([responses([1,2,3]*2),responses([2,3,1]*2)],0,1)==0
    same = responses([0]*6)
    assert stop_distributions([same,same],0,1) == dict(probe_x=1,probe_cut=0,probe_tv=0)
    mixed = responses([-1,0,1]*2)
    assert stop_distributions([mixed,mixed],0,1) == dict(probe_x=1/3,probe_cut=1/3,probe_tv=.8)
    assert decline([.5,.45,.46,.43,.41])==300
    assert decline([.5,.45,.45])==35
    assert decline([.5,.5,.44]) is None


def received_success():
    row = dict(n=10,matched=1,first=8,last=8,fast=8,time=4,silent=7,eligible=3,
               first_symbols=3,words=1,message_cuts=0,dialogue_cuts=0,writes=1,
               all_first=None,same_first=None)
    assert measures(row)['conditional'] == 1/3
    assert measures(row|dict(matched=0,first=2,last=2,fast=2))['conditional'] == 2/3
    assert measures(row|dict(first=10,last=10,silent=10,eligible=0))['conditional'] is None
    intervals = [dict(seed=s,k=k,rounds=t,mismatch_received=n)
                 for s,k,counts in [(1,0,[2,5,9]),(1,3000,[5,9,8]),(2,3000,[4,5,6])]
                 for t,n in zip([100,3000,10000],counts)]
    paired = outcomes([],[],intervals)[1]
    assert {r['contrast']:(r['mean'],r['n']) for r in paired} == {
        'received_initial':(7,1), 'received_after':(-1,1), 'received_total':(6,1)}


def example(n, delta, joint=False):
    return dict(difference=delta, joint_0=False,joint_3000=joint,seed=n)


def thresholds():
    short = dict(fast=3456,last=3456,time=13824)
    v = dict(first=3456,same_first=3264,same_changed=192)
    r = checks(v,short)
    assert r['task'] and r['symbols'] and r['joint'] and r['efficient']
    assert not checks(v|dict(first=3455),short)['task']
    assert not checks(v,short|dict(time=13825))['efficient']
    assert not checks(v|dict(same_first=3265),short)['drop']
    assert checks(v|dict(same_changed=0,same_first=3456),short)['drop'] is None
    assert checks(v|dict(first=2752,same_first=2560),short)['symbols']
    assert not checks(v|dict(first=2751,same_first=2559),short)['symbols']
    assert not any(gates(list(decisions([],range(16)))).values())
    for verify,total,need,joint in [(False,16,12,12),(True,30,23,27)]:
        rows=[example(i,192 if i<need else 0,i<joint) for i in range(total)]
        assert gates(rows,verify)==dict(effect=False,joint_0=False,joint_3000=True)
        rows[0]['difference'] += 192*(total-need)
        assert gates(rows,verify)['effect']
        rows[need-1]['difference'] = None
        rows[joint-1]['joint_3000'] = False
        assert not any(gates(rows,verify).values())
    assert tuple(round(x,3) for x in wilson(27,30)) == (.744,.965)
    assert describe([1,0,-1],True)['se'] == 1/(3**.5)


if __name__ == '__main__':
    communication()
    received_success()
    thresholds()
    print('C/D/L/B, sustained decline, gates, incomplete pairs and Wilson interval OK')
