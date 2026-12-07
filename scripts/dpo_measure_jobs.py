import argparse
import json
import random
from pathlib import Path
from dpo_pairs import read

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('sft',type=Path)
    parser.add_argument('dpo',type=Path)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--available',action='store_true',help='Score only questions with both saved answers, preserving original blind IDs')
    opt=parser.parse_args()
    questions={q['id']:q for q in read(Path('data/prepared/plant_care_pilot/cases.jsonl'))}
    rng=random.Random(3407)
    sets=[]
    for path in [opt.sft,opt.dpo]:
        a={r['id']:r for r in read(path)}
        assert len(a)==len(read(path))
        if opt.available and sets:
            assert a and a.keys() <= questions.keys()
        else:
            assert a.keys()==questions.keys() and len(a)==300
        sets.append(a)
    for key in sets[1]:
        a,b=[s[key] for s in sets]
        for field in ('question','messages','rendered_prompt','generation_seed','input_tokens'):
            assert a[field]==b[field],(key,field)
    jobs=[(i,k) for k in questions for i in [0,1]]
    rng.shuffle(jobs)
    opt.directory.mkdir(exist_ok=True,parents=True)
    mapping=[]
    for batch in range(2):
        result=[]
        for j,(i,k) in enumerate(jobs[batch*300:(batch+1)*300]):
            if k not in sets[1]:continue
            key=f'b{batch}-{j:03d}'
            mapping.append(dict(key=key,id=k,variant=['sft','dpo'][i]))
            result.append(dict(key=key,input=dict(question=questions[k]['question'],missing_information=questions[k]['missing_information'],answer=sets[i][k]['answer'])))
        (opt.directory/f'jobs-{batch}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in result))
    (opt.directory/'assignment.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in mapping))
if __name__=='__main__':main()
