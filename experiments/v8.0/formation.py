"""Reconcile per-population, equal-frequency comparisons through last training block."""
import csv
import json
from pathlib import Path
import sys


def export(root,last,partial=False):
    records=[]
    with (root/'ledger.csv').open() as table:
        for row in csv.DictReader(table):
            if int(row['id'])>last:
                break
            if partial and row['state'] not in ('maintained','lost','budget','stopped'):
                continue
            assert row['state'] in ('maintained','lost','budget','stopped')
            name=root/row['id']/(row['step']+'.spread.json')
            a=json.loads(name.read_text())
            columns=('all','ties','pairs','wins','equal','speaker_difference','hit_difference',
                     'lost_high','lost_low','fraction','excluded')
            assert a.get('pairs',0)+a.get('ties',0)<=a.get('all',0)
            records.append(dict(id=row['id'],end=row['step'],**{k:a.get(k,0) for k in columns}))
    with (root/'formation.csv').open('w') as out:
        w=csv.DictWriter(out,records[0],lineterminator='\n')
        w.writeheader()
        w.writerows(records)


if __name__=='__main__':
    export(Path('raw'),int(sys.argv[1]),'--partial' in sys.argv)
