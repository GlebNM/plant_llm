import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('training_run',type=Path)
    opt=parser.parse_args()
    state=json.loads((opt.training_run/'trainer_state.json').read_text())
    rows=state['log_history']
    if not any(r.get('step')==0 and 'eval_loss' in r for r in rows):
        metrics=json.loads((opt.training_run/'metrics.json').read_text())
        rows=[dict(metrics['initial'],step=0),*rows]
    fields=sorted({k for r in rows for k in r})
    with (opt.training_run/'history.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,keys,title in zip(axes.flat,[['loss'],['rewards/chosen','rewards/rejected'],['rewards/margins'],['rewards/accuracies']],['DPO loss','Награды','Разность наград','Доля упорядоченных пар']):
        for key in keys:
            for prefix,label,style in [('', 'Обучение','-'),('eval_','Валидация','o--')]:
                k=prefix+key;points=[(r['step'],r[k]) for r in rows if k in r and 'step' in r]
                if points:ax.plot(*zip(*points),style,label=label+(' '+key.split('/')[-1] if len(keys)>1 else ''),linewidth=1.2)
        ax.set_title(title);ax.set_xlabel('Шаг оптимизации');ax.legend(fontsize=8);ax.grid(alpha=.22)
    fig.savefig(opt.training_run/'dpo-curves.png',dpi=180)
if __name__=='__main__':main()
