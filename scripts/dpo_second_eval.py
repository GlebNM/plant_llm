import argparse
import csv
import json
import random
from collections import Counter
from math import comb
from pathlib import Path
from dpo_metrics import report
from dpo_pairs import read

def write(path,items):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items))
    tmp.replace(path)

def exact_p(wins,losses):
    discord=wins+losses
    return min(1.,2*sum(comb(discord,j) for j in range(min(wins,losses)+1))/2**discord)

def possible_p(pairs):
    counts={(pairs[0,1],pairs[1,0])}
    for (a,b),n in pairs.items():
        if None not in (a,b):continue
        transitions={(int(x<y),int(x>y)) for x in ([0,1] if a is None else [a]) for y in ([0,1] if b is None else [b])}
        for _ in range(n):
            counts={(w+dw,l+dl) for w,l in counts for dw,dl in transitions}
    values=[exact_p(w,l) for w,l in counts]
    return [min(values),max(values)]

def evaluate(stage,scope,model,home):
    if scope=='test':
        ids=read(home/'test-ids.jsonl')
        byid={r['id']:r for r in read('data/prepared/plant_care_pilot/cases.jsonl')}
        cards=[byid[r['id']] for r in ids]
    else:cards=read(home/'development.jsonl')
    ids=[r['id'] for r in cards]
    dest=home/f'{scope}-{model}'
    dest.mkdir(exist_ok=True)
    shuffled=[(v,i) for i in ids for v in ('sft',model)]
    random.Random(3407).shuffle(shuffled)
    assignment={f'case-{n:03}':(v,i) for n,(v,i) in enumerate(shuffled)}
    if stage in ('jobs','baseline-jobs','partial-jobs'):
        paths={v:home/f'{scope}-{v}-answers.jsonl' for v in ('sft',model)}
        selected=('sft',) if stage=='baseline-jobs' else ('sft',model)
        outputs={v:{r['id']:r for r in read(paths[v])} for v in selected}
        assert set(ids)==outputs['sft'].keys()
        if stage=='jobs':assert set(ids)==outputs[model].keys()
        if stage=='partial-jobs':assert outputs[model].keys()<=set(ids)
        for i in outputs.get(model,{}):
            a,b=[outputs[v][i] for v in ('sft',model)]
            assert all(a[k]==b[k] for k in ('question','messages','rendered_prompt','generation_seed','input_tokens','batch_members','backend'))
            if 'max_new_tokens' in a and 'max_new_tokens' in b:
                assert a['max_new_tokens']==b['max_new_tokens']
            if scope=='test':
                if model=='final' and (home/'selection.json').exists():
                    frozen=json.loads((home/'selection.json').read_text())
                    assert Path(b['adapter']).name=='adapter' and Path(b['adapter']).parent.name=='train-'+frozen['selected']
                assert a['max_new_tokens']==b['max_new_tokens']==512 and len(a['batch_members'])<=8
        if scope=='dev' and model!='ordinary' and not (dest/'labels.jsonl').exists():
            cached=home/'dev-ordinary'
            if (cached/'labels.jsonl').exists():
                sft_keys={r['key']:r['id'] for r in read(cached/'assignment.jsonl') if r['variant']=='sft'}
                assert sft_keys=={k:i for k,(v,i) in assignment.items() if v=='sft'}
                write(dest/'labels.jsonl',[r for r in read(cached/'labels.jsonl') if r['key'] in sft_keys])
        byid={r['id']:r for r in cards}
        write(dest/'assignment.jsonl',[dict(key=k,variant=v,id=i) for k,(v,i) in assignment.items()])
        jobs=[dict(key=k,input=dict(question=byid[i]['question'],missing_information=byid[i]['missing_information'],
                                   answer=outputs[v][i]['answer'])) for k,(v,i) in assignment.items() if v in selected and i in outputs[v]]
        assert len(jobs)==sum(len(rows) for rows in outputs.values())
        write(dest/{'jobs':'jobs.jsonl','baseline-jobs':'sft-jobs.jsonl','partial-jobs':'partial-jobs.jsonl'}[stage],jobs)
        return
    results={v:{} for v in ('sft',model)}
    for r in read(dest/'labels.jsonl'):
        v,i=assignment[r['key']]
        assert i not in results[v]
        results[v][i]=r['output']
    assert all(set(ids)==rows.keys() for rows in results.values())
    stats={}
    details=[]
    for name,predicate,feature in [('missing',lambda c:c['information_sufficiency']!='sufficient',lambda x:bool(x['matches'])),
        ('direct',lambda c:c['information_sufficiency']=='sufficient',lambda x:bool(x['direct_answer_quote']))]:
        pairs=Counter()
        for c in cards:
            if not predicate(c):continue
            val=[None if x is None or x['ambiguous'] else int(feature(x)) for x in (results[v][c['id']] for v in ('sft',model))]
            pairs[tuple(val)]+=1
            details.append(dict(id=c['id'],domain=c['domain'],metric=name,sft=val[0],dpo=val[1]))
        wins=pairs[0,1];losses=pairs[1,0];discord=wins+losses
        p=min(1.,2*sum(comb(discord,j) for j in range(min(wins,losses)+1))/2**discord)
        stats[name]=dict(n=sum(pairs.values()),wins=wins,losses=losses,ties=pairs[0,0]+pairs[1,1],
                         unresolved=sum(n for pair,n in pairs.items() if None in pair),p_exact_complete_pairs=p,p_exact_bounds=possible_p(pairs))
    with (dest/'transitions.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','domain','metric','sft','dpo'])
        writer.writeheader()
        writer.writerows(details)
    (dest/'paired.json').write_text(json.dumps(stats,indent=2))
    if scope=='test':report(cards,results['sft'],results[model],dest)
    print(stats)
def select_final(home, variants):
    def score(variant):
        stats=json.loads((home/f'dev-{variant}/paired.json').read_text())
        return tuple(stats[metric]['wins']-stats[metric]['losses'] for metric in ('missing','direct'))
    scores={name:score(name) for name in variants}
    for name in variants:
        directory=home/f'train-{name}'
        assert (directory/'metrics.json').is_file() and (directory/'adapter/adapter_model.safetensors').stat().st_size>0
    selected=max(variants,key=lambda v:(scores[v],v=='ordinary'))
    output=home/'selection.json'
    result=dict(selected=selected,dev_net=scores,adapter=str(home/f'train-{selected}/adapter'))
    if output.exists():
        assert json.loads(output.read_text())==json.loads(json.dumps(result)), 'A final adapter is already selected'
    else:
        with output.open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
    return selected

if __name__=='__main__':
    import sys
    if sys.argv[1:2]==['select']:
        picker=argparse.ArgumentParser()
        picker.add_argument('variants',nargs='+',choices=['ordinary','augmented'])
        picker.add_argument('--home',type=Path,default=Path('data/runs/plant_care_train_1000/20261207_dpo_clarification'))
        args=picker.parse_args(sys.argv[2:])
        print(select_final(args.home, [v for v in ('ordinary','augmented') if v in args.variants]))
        sys.exit(0)
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['jobs','baseline-jobs','partial-jobs','compare'])
    p.add_argument('scope',choices=['dev','test'])
    p.add_argument('model')
    p.add_argument('--home',type=Path,default=Path('data/runs/plant_care_train_1000/20261207_dpo_clarification'))
    a=p.parse_args()
    evaluate(a.stage,a.scope,a.model,a.home)
