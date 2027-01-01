"""Post hoc self-dialogue checks on published tables only. No training or evaluation."""
from csv import DictReader
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SIZES = (2, 3, 5, 9)
SEEDS = range(800, 808)


def read(path):
    with path.open() as source:
        return list(DictReader(source))


def self_rates():
    probes = {(int(r['seed']), int(r['size'])): int(r['eligible'])
              for r in read(ROOT/'explore_probes.csv')}
    rows = read(ROOT/'explore_runs.csv')
    partners = {(int(r['seed']), int(r['size'])): r for r in rows
                if (r['rounds'], r['matched'], r['own']) == ('10000', '0', '0')}
    rates = {}
    for r in rows:
        if (r['rounds'], r['matched'], r['own']) != ('10000', '0', '1'):
            continue
        key = int(r['seed']), int(r['size'])
        n, first, last, silent, message, timeout = (
            int(r[k]) for k in ('n', 'first', 'last', 'silent', 'message_cuts', 'dialogue_cuts'))
        # The initial utterance is shared by both evaluation branches.
        started = n - silent
        assert n == 1920 * key[1] and started == probes[key] > 0 and message == 0
        assert int(partners[key]['silent']) == silent and int(partners[key]['n']) == n
        gap = int(partners[key]['last']) - last
        wrong = started - last - timeout
        assert min(wrong, timeout, silent) >= 0 and first <= started and key not in rates
        rates[key] = dict(first=Fraction(first,n), last=Fraction(last,n),
                          net=Fraction(last-first,n), silent=Fraction(silent,n),
                          timeout=Fraction(timeout,n), wrong=Fraction(wrong,n), gap=Fraction(gap,n),
                          first_given_start=Fraction(first,started),
                          last_given_start=Fraction(last,started))
    assert set(rates) == {(s,n) for s in SEEDS for n in SIZES}
    return rates


def report(rates):
    print('Metric | 2, 3, 5, 9 people (mean / sample SD, %) | 9 minus 2 (mean SD SE +/0/-)')
    for name in rates[800,2]:
        values = [[100*rates[s,n][name] for s in SEEDS] for n in SIZES]
        diff = [b-a for a,b in zip(values[0],values[-1])]
        print(name, *(f'{float(mean(v)):.3f}/{stdev(v):.3f}' for v in values),
              f'{float(mean(diff)):+.4f} {stdev(diff):.3f} {stdev(diff)/len(diff)**.5:.3f}',
              sum(x>0 for x in diff),diff.count(0),sum(x<0 for x in diff))
    monotone = sum(all(rates[s,a]['last'] < rates[s,b]['last']
                       for a,b in zip(SIZES,SIZES[1:])) for s in SEEDS)
    print('Strictly increasing:',monotone,'/',len(SEEDS))


def previous_controls():
    rows = read(ROOT.parents[1]/'v3.0/stop_runs.csv')
    for condition in ('2D','3D'):
        for mode in ('normal','a','b','neutral','blind'):
            selected = [r for r in rows if r['model']=='rnn_independent_none'
                        and r['matched']=='0' and r['branch']=='self'
                        and r['condition']==condition and r['mode']==mode]
            assert sorted(int(r['seed']) for r in selected)==[100,101,102]
            values = [100*int(r['last'])/int(r['n']) for r in selected]
            print(condition,mode,f'{mean(values):.2f} ± {stdev(values):.2f}')


if __name__ == '__main__':
    report(self_rates())
    previous_controls()
