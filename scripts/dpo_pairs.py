import argparse
import json
from pathlib import Path

def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

def pair(case_id, votes, answers, reviewed):
    first,second=[votes[f'{case_id}/{v}'] for v in (1,2)]
    if first is None or second is None:return None
    if {first['decision'],second['decision']}!={'A','B'}:return None
    if first['category']!=second['category'] and case_id not in reviewed:return None
    win=1 if first['decision']=='A' else 2
    a,b=[answers[f'{case_id}/{v}'] for v in (win,3-win)]
    if a['answer']==b['answer']:return None
    assert a['messages']==b['messages']
    return dict(id=case_id,prompt=a['messages'],chosen=[dict(role='assistant',content=a['answer'])],rejected=[dict(role='assistant',content=b['answer'])])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path);parser.add_argument('out',type=Path)
    opt=parser.parse_args(); r=opt.run
    files=[r.with_name('20261206_dpo_pilot')/'answers.jsonl',r/'answers.jsonl']
    answers={x['id']:x for p in files if p.exists() for x in read(p)}
    votes={x['key']:x['output'] for p in [r/'rank.jsonl',r/'full-rank.jsonl'] if p.exists() for x in read(p)}
    reviewed={x['id'] for x in read(r/'reason-review.jsonl') if x['compatible']}
    validation={x['id'] for x in read(r/'validation-order.jsonl')}
    opt.out.mkdir(exist_ok=True,parents=True)
    order=read(r.with_name('20261206_dpo_pilot')/'questions.jsonl')+read(r/'questions.jsonl')
    for split,target in [('train',300),('validation',60)]:
        items=[]
        for x in order:
            i=x['id']
            if (i in validation)!=(split=='validation') or not all(f'{i}/{v}' in votes for v in (1,2)):continue
            record=pair(i,votes,answers,reviewed)
            if record:items.append(dict(source_group_id=x['source_group_id'],**record))
        print(split,len(items),flush=True)
        dst=opt.out/f'{split}.jsonl'
        tmp=dst.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in items[:target]))
        tmp.replace(dst)
if __name__=='__main__':main()
