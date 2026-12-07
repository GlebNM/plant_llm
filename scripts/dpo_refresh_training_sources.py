from datetime import datetime,timezone
from pathlib import Path
import json
import requests
from dpo_pairs import read

def collect(run):
    p=Path('data/prepared/plant_care_train_1000')
    cards={c['id']:c for c in read(p/'cases.jsonl')}
    sources={str(r['answer_id']):r for r in read(p/'source_records.jsonl')}
    wanted={str(cards[q['id']]['source_answer_id']):q['id'] for q in read(run/'guided-prompts.jsonl')}
    assert len(wanted)==len(read(run/'guided-prompts.jsonl'))
    results=[]
    for start in range(0,len(wanted),32):
        keys=list(wanted)[start:start+32]
        url='https://api.stackexchange.com/2.3/answers/'+';'.join(keys)
        response=requests.get(url,params={'site':'gardening','filter':'withbody','pagesize':100},timeout=30)
        response.raise_for_status()
        data=response.json()
        for row in data['items']:
            k=str(row['answer_id']); src=sources[k]
            assert str(row['question_id'])==str(src['question_id'])
            results.append(dict(id=wanted[k],answer_id=k,url=src['answer_url'],body=row['body'],
                                license=row.get('content_license',src['answer_license']),
                                retrieved_at=datetime.now(timezone.utc).isoformat()))
        if data.get('backoff'):
            from time import sleep
            sleep(data['backoff'])
    with (run/'training-sources.jsonl').open('w') as stream:
        for r in results:print(json.dumps(r,ensure_ascii=False),file=stream)
    print(len(results),'public answers retrieved')
if __name__=='__main__':
    collect(Path('data/runs/plant_care_train_1000/20261207_dpo_clarification'))
