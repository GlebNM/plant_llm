import json
import random
from collections import Counter
from pathlib import Path
from dpo_pairs import read

root=Path('data')
first=root/'runs/plant_care_train_1000/20261206_dpo_sol'
run=root/'runs/plant_care_train_1000/20261207_dpo_clarification'
run.mkdir(exist_ok=True)
def write(name,items):
    path=run/name
    text=''.join(json.dumps(i,ensure_ascii=False)+'\n' for i in items)
    if path.exists() and path.read_text()!=text:
        raise ValueError(f'Selection changed: {path}')
    path.write_text(text)
cards={c['id']:c for c in read(root/'prepared/plant_care_train_1000/cases.jsonl')}
jobs={x['key']:x['input'] for phase in ('rank','full-rank') for x in read(first/f'{phase}-jobs.jsonl')}
pilot={r['key'] for r in read(first/'targeted48-jobs.jsonl')}
oldval={c['id'] for c in read(root/'prepared/plant_care_dpo/validation.jsonl')}
trainids={c['id'] for c in read(root/'prepared/plant_care_train_1000/train.jsonl')}
val=set(cards)-trainids
used=set()
for name,ids in [('train',trainids),('validation',oldval)]:
    rows=[]
    for i in sorted(ids):
        if cards[i]['information_sufficiency']!='partial' or f'{i}/1' in pilot or f'{i}/1' not in jobs:continue
        for n in (1,2):
            k=f'{i}/{n}'
            rows.append(dict(key=k,input=dict(jobs[k],missing_information=cards[i]['missing_information'])))
        used.add(i)
    write(f'{name}-jobs.jsonl',rows)
    print(name,len(rows))
rng=random.Random(3407)
dev=[]
for suff,n in [('partial',24),('sufficient',8)]:
    pool=[i for i in sorted(val) if f'{i}/1' not in jobs and cards[i]['information_sufficiency']==suff]
    for domain in ('indoor','garden'):
        sub=[i for i in pool if cards[i]['domain']==domain]
        picked=rng.sample(sub,min(n//2,len(sub)))
        dev+=picked
    prior=sum(cards[i]['information_sufficiency']==suff for i in dev)
    dev+=rng.sample([i for i in pool if i not in dev],n-prior)
write('development.jsonl',[cards[i] for i in dev])
cases=read(root/'prepared/plant_care_pilot/cases.jsonl')
seen={r['id'] for r in read(root/'runs/plant_care_pilot/20261207_dpo_4b_partial131/answers.jsonl')}
test=[r for r in cases if r['id'] not in seen]
assert len(seen)==131 and len(test)==169 and sum(r['information_sufficiency']!='sufficient' for r in test)==117
assert not ({r['source_group_id'] for r in test}&{cards[i]['source_group_id'] for i in trainids|val})
write('test-ids.jsonl',[{'id':r['id'],'source_group_id':r['source_group_id'],'information_sufficiency':r['information_sufficiency']} for r in test])
print('dev',len(dev),'test',Counter(r['information_sufficiency'] for r in test))
write('dev-prompts.jsonl',[dict(id=i,question=cards[i]['question'],generation_seed=9000+n) for n,i in enumerate(dev)])
baseline={r['id']:r for r in read(root/'runs/plant_care_pilot/20261104_132617_qwen35_4b_lora_nonthinking/answers.jsonl')}
write('test-prompts.jsonl',[dict(id=r['id'],question=r['question'],generation_seed=baseline[r['id']]['generation_seed']) for r in test])
