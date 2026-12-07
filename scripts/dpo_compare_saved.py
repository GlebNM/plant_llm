import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from dpo_metrics import report
from dpo_pairs import read

def compare(directory, available=False):
    mappings={x['key']:x for x in read(directory/'assignment.jsonl')}
    labels={v:{} for v in ['sft','dpo']}
    for part in range(2):
        for row in read(directory/f'labels-{part}.jsonl'):
            key=row['key']
            link=mappings[key]
            if link['id'] in labels[link['variant']]:raise ValueError('Duplicate scored answer')
            labels[link['variant']][link['id']]=row['output']
    cases=read(Path('data/prepared/plant_care_pilot/cases.jsonl'))
    assert len(cases)==300
    expected={x['id'] for x in mappings.values()} if available else {c['id'] for c in cases}
    assert expected and all(rows.keys()==expected for rows in labels.values())
    cases=[c for c in cases if c['id'] in expected]
    report(cases,labels['sft'],labels['dpo'],directory)
    with (directory/'answer-metrics.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['id','group','model','relevant_clarification','direct','premature','extra','inquiries','ambiguous','technical_failure'])
        for c in cases:
            for variant,rows in labels.items():
                x=rows[c['id']]
                if x is None:
                    writer.writerow([c['id'],c['information_sufficiency'],variant,None,None,None,None,None,None,True])
                    continue
                writer.writerow([c['id'],c['information_sufficiency'],variant,bool(x['matches']),bool(x['direct_answer_quote']),
                    bool(x['premature_intervention_quote']),bool(x['extra_inquiries']),len(x['inquiries']),x['ambiguous'],False])
    print({v:mean(len(x['inquiries']) for x in rows.values() if x is not None) for v,rows in labels.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--available',action='store_true')
    args=p.parse_args();compare(args.directory,args.available)
