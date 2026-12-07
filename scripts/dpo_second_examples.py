from pathlib import Path
import json,csv,sys
from collections import defaultdict,Counter
root=Path('data/runs/plant_care_train_1000/20261207_dpo_clarification')
read=lambda f:[json.loads(s) for s in f.read_text().splitlines()]
scope=sys.argv[1]
v=sys.argv[2]
dest=root/f'{scope}-{v}'
selected=read(root/('test-ids.jsonl' if scope=='test' else 'development.jsonl'))
cards=read(Path('data/prepared/plant_care_pilot/cases.jsonl')) if scope=='test' else selected
cards={q['id']:q for q in cards}
a={k:{r['id']:r for r in read(root/f'{scope}-{k}-answers.jsonl')} for k in ['sft',v]}
assignment={r['key']:(r['variant'],r['id']) for r in read(dest/'assignment.jsonl')}
scores={assignment[r['key']]:r['output'] for r in read(dest/'labels.jsonl')}
with (dest/'transitions.csv').open() as f: changes=list(csv.DictReader(f))
grouped=defaultdict(Counter)
for r in changes:grouped[(r['metric'],r['domain'])][r['sft'],r['dpo']]+=1
with (dest/'by-domain.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['metric','domain','n','wins','losses','ties','unresolved'])
 for (metric,domain),c in sorted(grouped.items()):
  w.writerow([metric,domain,sum(c.values()),c['0','1'],c['1','0'],c['0','0']+c['1','1'],sum(n for k,n in c.items() if '' in k)])
lines=['# Примеры ответов','']
for s,d,label in [('0','1','Появилось полезное уточнение'),('1','0','Потеряно полезное уточнение'),('1','1','Обе модели помогают выяснить условие'),('0','0','Обе модели пропустили уточнение')]:
 sample=sorted(r['id'] for r in changes if r['metric']=='missing' and r['sft']==s and r['dpo']==d)
 if not sample:continue
 i=sample[0];lines+=['## '+label,f"\nПервый по ID случай этой категории — {i}.", '',cards[i]['question'],'','**Каких сведений не хватает.** '+' '.join(x['reason'] for x in cards[i]['missing_information']),'']
 for k,title in [('sft','SFT'),(v,'DPO')]:
  quotes=' '.join(m['quote'] for m in scores[k,i]['matches'])
  lines+=['**'+title+'**','',a[k][i]['answer'],'',('**Что засчитал Sol.** '+quotes) if quotes else 'Sol не нашёл полезного уточнения.','']
(dest/'examples.md').write_text('\n'.join(lines))
