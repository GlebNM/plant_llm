import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from dpo_pairs import read

def run(directory, summarize):
    jobs = {j['key']: j['input'] for phase in ('rank-jobs', 'full-rank-jobs')
            for j in read(directory / f'{phase}.jsonl')}
    train = {x['id'] for x in read(Path('data/prepared/plant_care_train_1000/train.jsonl'))}
    cards = {c['id']: c for c in read(Path('data/prepared/plant_care_train_1000/cases.jsonl'))
             if c['id'] in train and c['information_sufficiency'] == 'partial' and f"{c['id']}/1" in jobs}
    assert len(cards) == 172
    selected = random.Random(3407).sample(sorted(cards), 48)
    if not summarize:
        with (directory / 'targeted48-jobs.jsonl').open('w') as stream:
            for i in selected:
                first, second = [jobs[f'{i}/{k}'] for k in (1, 2)]
                assert first['A'] == second['B'] and first['B'] == second['A']
                for k, item in enumerate((first, second), 1):
                    payload = dict(item, missing_information=cards[i]['missing_information'])
                    print(json.dumps(dict(key=f'{i}/{k}', input=payload), ensure_ascii=False), file=stream)
        return
    results = {r['key']: r['output'] for r in read(directory / 'targeted48.jsonl')}
    followup = directory / 'targeted48-followup.jsonl'
    if followup.exists():
        for r in read(followup):
            assert r['key'] not in results
            results[r['key']] = r['output']
    assert set(results) <= {f'{i}/{k}' for i in selected for k in (1, 2)}
    counts = Counter()
    accepted = []
    saved = {r['id']: r for file in (directory.with_name('20261206_dpo_pilot')/'answers.jsonl', directory/'answers.jsonl')
             for r in read(file)}
    with (directory / 'targeted48-outcomes.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id','order_1','order_2','outcome','preferred_variant'])
        for i in selected:
            a, b = [(results.get(f'{i}/{k}') or {}).get('decision', 'technical') for k in (1, 2)]
            winner = ''
            if {a,b} == {'A','B'}:
                status, winner = 'accepted', 1 if a == 'A' else 2
                chosen, rejected = [saved[f'{i}/{k}'] for k in (winner,3-winner)]
                assert chosen['messages'] == rejected['messages']
                assert chosen['answer'] != rejected['answer']
                assert chosen['answer'] == jobs[f'{i}/1']['A' if winner==1 else 'B']
                accepted.append(dict(id=i,source_group_id=cards[i]['source_group_id'],prompt=chosen['messages'],
                                     chosen=[dict(role='assistant',content=chosen['answer'])],
                                     rejected=[dict(role='assistant',content=rejected['answer'])]))
            elif 'technical' in (a,b):
                status = 'technical'
            elif a in ('A','B') and b in ('A','B'):
                status = 'reversed_winner'
            else:
                status = 'abstained'
            counts[status] += 1
            writer.writerow([i,a,b,status,winner])
    with (directory/'targeted48-pairs.jsonl').open('w') as stream:
        for record in accepted:
            print(json.dumps(record,ensure_ascii=False),file=stream)
    print(dict(counts))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args()
    run(args.directory,args.summarize)
