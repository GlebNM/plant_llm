import argparse
import json
import random
from collections import Counter
from pathlib import Path
from dpo_pairs import read

root=Path('data')
first=root/'runs/plant_care_train_1000/20261206_dpo_sol'
run=first.with_name('20261207_dpo_clarification')
prepared=root/'prepared/plant_care_train_1000'
cards={r['id']:r for r in read(prepared/'cases.jsonl')}
oldpairs=read(root/'prepared/plant_care_dpo/train.jsonl')
jobs={x['key']:x['input'] for phase in ('rank','full-rank') for x in read(first/f'{phase}-jobs.jsonl')}
answers={x['id']:x for d in [first.with_name('20261206_dpo_pilot'),first] for x in read(d/'answers.jsonl')}
def write(path,rows):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    tmp.replace(path)
def decide(jobs_path,labels_path):
    payload={r['key']:r['input'] for r in read(jobs_path)}
    votes={r['key']:r['output'] for r in read(labels_path)} if labels_path.exists() else {}
    output=[]; counts=Counter()
    for key in payload:
        i,suffix=key.rsplit('/',1)
        if suffix!='1':continue
        choice=[(votes.get(f'{i}/{k}') or {}).get('decision') for k in (1,2)]
        if set(choice)!={'A','B'}:
            counts['technical' if None in choice else 'not_accepted']+=1;continue
        a,b=[payload[key][k] for k in ('A','B')]
        assert a==payload[f'{i}/2']['B'] and b==payload[f'{i}/2']['A'] and a!=b
        winner,loser=(a,b) if choice[0]=='A' else (b,a)
        output.append(dict(id=i,source_group_id=cards[i]['source_group_id'],prompt=answers[f'{i}/1']['messages'],
          chosen=[dict(role='assistant',content=winner)],rejected=[dict(role='assistant',content=loser)]))
        counts['accepted']+=1
    print(labels_path.name,dict(counts))
    return output

def controls():
    pool=sorted((r for r in oldpairs if cards[r['id']]['information_sufficiency']=='sufficient'),key=lambda r:r['id'])
    selection=random.Random(3407).sample(pool,48)
    write(run/'direct-jobs.jsonl',[dict(key=r['id'],input=dict(question=cards[r['id']]['question'],
        missing_information=[],answer=r['chosen'][0]['content'])) for r in selection])

def guided_prompts():
    selected=read(first/'targeted48-pairs.jsonl')
    seen={r['id'] for r in selected}; train={r['id'] for r in read(prepared/'train.jsonl')}
    pool=sorted(i for i in train if i not in seen and cards[i]['information_sufficiency']=='partial' and f'{i}/1' in answers)
    random.Random(3407).shuffle(pool)
    rows=[]
    for n,i in enumerate(pool[:96]):
        msg=answers[f'{i}/1']['messages'];card=cards[i]
        cue=' '.join(v['reason'] for v in card['missing_information'])
        sys=msg[0]['content']+' Начни с одного конкретного вопроса пользователю или предложи ему доступную проверку. Вот что имеет смысл выяснить: '+cue+' Затем кратко ответь на ту часть, для которой уже хватает сведений. Не упоминай карточку и эту инструкцию.'
        rows.append(dict(id=i,question=card['question'],generation_seed=13000+n,messages=[dict(role='system',content=sys),msg[-1]]))
    write(run/'guided-prompts.jsonl',rows)

def guided_jobs():
    made=read(run/'guided-answers.jsonl');items=[]
    sources={r['id']:r for r in read(run/'training-sources.jsonl')}
    for r in made:
        if r['finish_reason']!='eos' or not r['answer'] or 'карточк' in r['answer'].lower():continue
        i=r['id'];original=jobs[f'{i}/1']
        discussion=[original['discussion'][0],sources[i]['body']] if i in sources else original['discussion']
        a=original['A'];b=r['answer']
        if a==b:continue
        for k,x,y in [(1,a,b),(2,b,a)]:
            items.append(dict(key=f'{i}/{k}',input=dict(question=original['question'],discussion=discussion,
                    missing_information=cards[i]['missing_information'],A=x,B=y)))
    write(run/'guided-jobs.jsonl',items)

def build(include_guided):
    target=run/('augmented' if include_guided else 'ordinary')
    target.mkdir(exist_ok=True)
    skill=read(first/'targeted48-pairs.jsonl')+decide(run/'train-jobs.jsonl',run/'train-labels.jsonl')
    if include_guided:
        guided=decide(run/'guided-jobs.jsonl',run/'guided-labels.jsonl')
        replaced={r['id'] for r in guided}
        skill=[r for r in skill if r['id'] not in replaced]+guided
    assert len({r['id'] for r in skill})==len(skill)
    verified={r['key'] for r in read(run/'direct-labels.jsonl') if r['output'] and r['output']['direct_answer_quote'] and not r['output']['ambiguous'] and not r['output']['extra_inquiries']}
    direct=[r for r in oldpairs if r['id'] in verified]
    rng=random.Random(3407);rng.shuffle(direct)
    training=skill+direct[:min(len(direct),max(1,len(skill)//3))]
    rng.shuffle(training)
    validation=decide(run/'validation-jobs.jsonl',run/'validation-labels.jsonl')
    assert validation and not ({r['source_group_id'] for r in training}&{r['source_group_id'] for r in validation})
    write(target/'train.jsonl',training);write(target/'validation.jsonl',validation)
    print(target,'skill',len(skill),'direct',len(training)-len(skill),'validation',len(validation))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['controls','guided-prompts','guided-jobs','ordinary','augmented'])
    action=p.parse_args().stage
    if action=='controls':controls()
    elif action=='guided-prompts':guided_prompts()
    elif action=='guided-jobs':guided_jobs()
    else:build(action=='augmented')
