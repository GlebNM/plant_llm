import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]

def keyed(path):
    rows=read(path); out={r['key']:r['output'] for r in rows}
    assert len(out)==len(rows)
    return out

def report(cases,sft,dpo,folder):
    rng=random.Random(3407);summary={}
    definitions=[
        ('missing',['partial','insufficient'],lambda x:bool(x['matches'])),
        ('partial',['partial'],lambda x:bool(x['matches'])),
        ('clarify_first',['insufficient'],lambda x:bool(x['matches'])),
        ('direct',['sufficient'],lambda x:bool(x['direct_answer_quote'])),
        ('partial_with_answer',['partial'],lambda x:bool(x['matches'] and x['direct_answer_quote'])),
        ('premature',['insufficient'],lambda x:bool(x['premature_intervention_quote'])),
        ('extra',['sufficient','partial','insufficient'],lambda x:bool(x['extra_inquiries']))]
    for name,modes,feature in definitions:
        selected=[c for c in cases if c['information_sufficiency'] in modes]
        assert len({c['source_group_id'] for c in selected})==len(selected)
        transitions=[];labels=[[],[]]
        for c in selected:
            x,y=sft[c['id']],dpo[c['id']]
            values=[None if row is None or row['ambiguous'] else int(feature(row)) for row in (x,y)]
            for i,v in enumerate(values):labels[i].append(v)
            transitions.append(tuple(values))
        n=len(selected)
        wins=transitions.count((0,1));losses=transitions.count((1,0))
        bounds=lambda v:(sum(x==1 for x in v)/n,sum(x!=0 for x in v)/n)
        diff=[((0 if b is None else b)-(1 if a is None else a),(1 if b is None else b)-(0 if a is None else a)) for a,b in transitions]
        bootstrap_low=[];bootstrap_high=[]
        for _ in range(4000):
            sampled=rng.choices(diff,k=n)
            bootstrap_low.append(sum(x[0] for x in sampled)/n)
            bootstrap_high.append(sum(x[1] for x in sampled)/n)
        summary[name]=dict(n=n,sft_technical=sum(sft[c['id']] is None for c in selected),dpo_technical=sum(dpo[c['id']] is None for c in selected),sft_bounds=bounds(labels[0]),dpo_bounds=bounds(labels[1]),wins=wins,losses=losses,
            ties=sum(a==b and a is not None for a,b in transitions),open=sum(None in v for v in transitions),
            delta_bounds=[mean(x[i] for x in diff) for i in [0,1]],bootstrap95=[sorted(bootstrap_low)[99],sorted(bootstrap_high)[3899]])
    (folder/'comparison.json').write_text(json.dumps(summary,indent=2))
    with (folder/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['metric',*summary['missing']]);writer.writeheader()
        for k,r in summary.items():writer.writerow(dict(metric=k,**r))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['cases','sft','dpo','folder']:p.add_argument(name,type=Path)
    opt=p.parse_args()
    report(read(opt.cases),keyed(opt.sft),keyed(opt.dpo),opt.folder)
