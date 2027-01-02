"""Compact analysis tables for a specified contiguous set of finished runs."""
from status import Path, read, status, sys
import json
import csv


def export(last, partial=False):
    root=Path('raw')
    summaries=[]
    categories=[]
    for i in range(1,last+1):
        base=root/str(i)
        state,t,_=status(base)
        if partial and state not in ('maintained','lost','budget') and not (base/f'{t}.stop').exists():
            continue
        if state in ('maintained','lost'):
            label=next(base.glob('analyze-*.txt')).stem
        else:
            assert state=='budget' or (base/f'{t}.stop').exists()
            label=str(t)
        _,ev=read(base,label)
        record=json.loads((base/f'{label}.json').read_text())
        for m in (0,1):
            a=record[str(m)]
            assert a['wins']==sum(v[1] for (i0,j,match),v in ev.items() if match==m)
            assert a['trials']==sum(sum(v) for (i0,j,match),v in ev.items() if match==m)
            for ok in (0,1):
                total=0
                for group in ('no_delivery','repeat_no_exit','repeat_response','repeat_word',
                              'revisit','restart_at_goal','pass','detour','unfinished',
                              'single_shortest','same_shortest','switch_shortest'):
                    k=f'{group}_{ok}'
                    count=a.get(k,0)
                    if count:
                        total+=count
                        categories.append(dict(id=i,label=label,matched=m,ok=ok,group=group,
                                               count=count,example=record['examples'][f'{m}_{k}']))
                assert total==(a['wins'] if ok else a['trials']-a['wins'])
            row=dict(id=i,label=label,matched=m)
            for k in ('trials wins cost symbols moves sent dialogues_with_word stops stop_without_move '
                      'initial_EOS_0 initial_EOS_1 passed_0 passed_1 after_goal_0 after_goal_1 '
                      'cycled_0 cycled_1 same_pair other_pair unmatched').split():
                row[k]=a.get(k,0)
            for k in ('C','P','L','L_missing','L_wrong','within','D','J','swap','other'):
                row[k],row[k+'_n']=record.get('vocabulary',{}).get(k,('','')) if not m else ('','')
            summaries.append(row)
    for name,rows in [('outcomes',summaries),('classes',categories)]:
        with (root/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    export(int(sys.argv[1]),'--partial' in sys.argv)
