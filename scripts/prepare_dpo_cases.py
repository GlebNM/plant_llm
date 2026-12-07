import json
import random
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = root / 'data'
run = data / 'runs/plant_care_train_1000/20261206_dpo_sol'
def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def write(name, rows):
    content=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows)
    path=run/name
    if path.exists() and path.read_text()!=content:
        raise ValueError(f'Selection already frozen: {path}')
    path.write_text(content)

def main():
    directory=data/'prepared/plant_care_train_1000'
    training={x['id']:x for x in read(directory/'cases.jsonl')}
    test=read(data/'prepared/plant_care_pilot/cases.jsonl')
    pilot=read(run.with_name('20261206_dpo_pilot')/'questions.jsonl')
    pilot_ids={q['id'] for q in pilot}
    groups=[{x['source_group_id'] for x in read(directory/f'{split}.jsonl')} for split in ['train','validation']]
    test_groups={x['source_group_id'] for x in test}
    assert not (groups[0]&groups[1] or test_groups&groups[0] or test_groups&groups[1])
    assert not ({x['question'].strip() for x in test}&{x['question'].strip() for x in training.values()})
    assert all(all(m['reason'].strip() for m in x['missing_information']) for x in test)
    rng=random.Random(3407)
    for split in ['train','validation']:
        rows=read(directory/f'{split}.jsonl')
        if split=='train': assert pilot_ids <= {x['id'] for x in rows}
        candidates=[training[x['id']] for x in rows if x['id'] not in pilot_ids]
        rng.shuffle(candidates)
        write(f'{split}-order.jsonl',[{k:x[k] for k in ('id','source_group_id','domain','question','missing_information','information_sufficiency')} for x in candidates])
    strata=defaultdict(list)
    for x in test:strata[x['domain'],x['information_sufficiency']].append(x)
    counts={k:len(v)//5 for k,v in strata.items()}
    for k in sorted(strata,key=lambda k:-(len(strata[k])%5))[:60-sum(counts.values())]:counts[k]+=1
    selected=[r for k in sorted(strata) for r in rng.sample(strata[k],counts[k])]
    assert len(selected)==60
    write('source-check-ids.jsonl',[{'id':r['id'],'group':r['source_group_id']} for r in selected])

if __name__=='__main__':main()
