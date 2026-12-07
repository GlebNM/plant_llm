import argparse
import json
from pathlib import Path
from dpo_pairs import read

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    opt=parser.parse_args()
    r=opt.run
    data=Path('data/prepared/plant_care_train_1000')
    source={x['answer_id']:x for x in read(data/'source_records.jsonl')}
    cases={x['id']:x for x in read(data/'cases.jsonl')}
    answers={x['id']:x for x in read(r/'answers.jsonl')}
    jobs=[]
    for q in read(r/'questions.jsonl'):
        i=q['id']
        if not all(f'{i}/{v}' in answers for v in (1,2)):continue
        origin=source[cases[i]['source_answer_id']]
        for n in (1,2):
            key=f'{i}/{n}'
            a,b=answers[key],answers[f'{i}/{3-n}']
            assert a['question']==b['question']==q['question']
            jobs.append(dict(key=key,input=dict(question=q['question'],discussion=[origin['question_html'],origin['answer_html']],A=a['answer'],B=b['answer'])))
    (r/'full-rank-jobs.jsonl').write_text(''.join(json.dumps(j,ensure_ascii=False)+'\n' for j in jobs))
if __name__=='__main__':main()
