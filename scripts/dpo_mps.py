import argparse
import json
import random
import time
from pathlib import Path
import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer, GenerationConfig, LogitsProcessor, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration
from dpo_pairs import read

TRAIN_ROOT = Path('data/runs/plant_care_train_1000')
SFT = TRAIN_ROOT/'20261104_121327_qwen35_4b_lora_epoch1/adapter'
CONFIG = Path('data/runs/plant_care_pilot/20261104_132617_qwen35_4b_lora_nonthinking/config.json')

def load(base, adapter, training, device='mps'):
    available=torch.backends.mps.is_available() if device=='mps' else torch.cuda.is_available()
    assert available, f'PyTorch needs access to {device}'
    full=Qwen3_5ForConditionalGeneration.from_pretrained(base,dtype=torch.bfloat16 if training else torch.float16,attn_implementation='eager')
    with torch.device('meta'):
        text=Qwen3_5ForCausalLM(full.config.text_config)
    text.model=full.model.language_model
    text.lm_head=full.lm_head
    text.generation_config=full.generation_config
    del full
    assert not any(t.is_meta for t in text.parameters())
    model=PeftModel.from_pretrained(text,str(adapter),is_trainable=training)
    saved=load_file(str(adapter/'adapter_model.safetensors'))
    loaded=get_peft_model_state_dict(model)
    assert saved.keys()==loaded.keys() and all(torch.equal(v.cpu(),saved[k]) for k,v in loaded.items())
    print('verified',len(saved),'SFT/DPO adapter tensors',flush=True)
    model.get_base_model().set_attn_implementation('eager')
    if not training:
        model=model.merge_and_unload()
    model.to(device)
    tok=AutoTokenizer.from_pretrained(base,padding_side='left')
    tok.eos_token='<|im_end|>'
    assert tok.eos_token_id==248046
    return model,tok

class SampleEachRow(LogitsProcessor):
    def __init__(self,width,seeds,cfg,device):
        self.width=width
        self.options=cfg['generation']
        self.penalty=cfg['presence_penalty']
        self.bad=torch.zeros(len(seeds),dtype=torch.bool,device=device)
        self.uniform=torch.tensor([[rng.random() for _ in range(self.options['max_new_tokens'])]
                                   for rng in map(random.Random,seeds)],device=device)

    def __call__(self,ids,scores):
        generated=ids[:,self.width:]
        if generated.numel():
            seen=torch.zeros_like(scores,dtype=torch.bool)
            seen.scatter_(1,generated,True)
            scores=scores-self.penalty*seen
        values,indices=torch.topk(scores,self.options['top_k'])
        self.bad |= ~torch.isfinite(values).all(dim=1)
        prob=(values.float()/self.options['temperature']).softmax(-1)
        prob=prob.masked_fill(prob.cumsum(-1)-prob>=self.options['top_p'],0)
        cdf=(prob/prob.sum(-1,keepdim=True)).cumsum(-1)
        idx=(cdf<self.uniform[:,generated.shape[1],None]).sum(-1,keepdim=True).clamp_max(indices.shape[-1]-1)
        return torch.zeros_like(scores).scatter_(1,indices.gather(1,idx),1.)

def generate(opt,model,tok,cfg):
    model.eval()
    out=opt.output
    rows=read(opt.questions)
    assert len({r['id'] for r in rows})==len(rows)
    previous={r['id'] for r in read(out)} if out.exists() else set()
    for pos in range(0,len(rows),opt.batch):
        group=rows[pos:pos+opt.batch]
        if all(r['id'] in previous for r in group):continue
        messages=[r.get('messages') or [{'role':'system','content':cfg['system_prompt']},{'role':'user','content':r['question']}] for r in group]
        prompts=[tok.apply_chat_template(m,tokenize=False,enable_thinking=False,add_generation_prompt=True) for m in messages]
        inp=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to(opt.device)
        width=inp.input_ids.shape[1]
        seeds=[r['generation_seed'] for r in group]
        sample=SampleEachRow(width,seeds,cfg,opt.device)
        gen=GenerationConfig(do_sample=False,max_new_tokens=opt.tokens or cfg['generation']['max_new_tokens'],
                             eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True)
        started=time.monotonic()
        with torch.inference_mode():
            output=model.generate(**inp,generation_config=gen,logits_processor=[sample])
        if sample.bad.any().item():
            raise FloatingPointError('Nonfinite logits in generation batch')
        result=output[:,width:].cpu().tolist()
        elapsed=time.monotonic()-started
        with out.open('a') as f:
            for i,(r,ids) in enumerate(zip(group,result)):
                if r['id'] in previous:continue
                ended=tok.eos_token_id in ids
                if ended:ids=ids[:ids.index(tok.eos_token_id)+1]
                row=dict(id=r['id'],question=r['question'],messages=messages[i],rendered_prompt=prompts[i],
                    generation_seed=seeds[i],answer=tok.decode(ids,skip_special_tokens=True).strip(),
                    raw_response=tok.decode(ids,skip_special_tokens=False),input_tokens=int(inp.attention_mask[i].sum().item()),
                    output_tokens=len(ids),finish_reason='eos' if ended else 'length',batch_seconds=elapsed,
                    adapter=str(opt.adapter),batch_members=[g['id'] for g in group],backend='pytorch-'+opt.device,max_new_tokens=gen.max_new_tokens)
                print(json.dumps(row,ensure_ascii=False),file=f)
        print('batch',pos,len(group),'seconds',round(elapsed,2),'tokens',sum(len(r) for r in result),flush=True)

def train(opt,model,tok):
    from datasets import load_dataset
    from transformers import TrainerCallback
    from transformers.models.auto import modeling_auto
    if not hasattr(modeling_auto,'MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES'):
        modeling_auto.MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES=modeling_auto.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    from trl import DPOConfig
    from train_dpo import PlantDPOTrainer,last_checkpoint
    from trl.trainer import dpo_trainer
    from trl.trainer.utils import selective_log_softmax
    def token_logps(logits, labels):
        return selective_log_softmax(logits, labels).float()
    dpo_trainer.selective_log_softmax=token_logps
    ds=load_dataset('json',data_files={k:str(opt.data/f'{k}.jsonl') for k in ('train','validation')})
    def render(row):
        prompt=tok.apply_chat_template(row['prompt'],tokenize=False,enable_thinking=False,add_generation_prompt=True)
        branches={n:row[n][0]['content'] for n in ('chosen','rejected')}
        assert all(len(tok.encode(prompt,add_special_tokens=False))+len(tok.encode(x,add_special_tokens=False))+1<=2048 for x in branches.values())
        return dict(prompt=prompt,**branches)
    ds=ds.map(render,remove_columns=ds['train'].column_names)
    if opt.chunk_implementation=='doubling':
        from dpo_mps_chunk import chunk_rule
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
        blocks=[m for m in model.modules() if isinstance(m,Qwen3_5GatedDeltaNet)]
        assert len(blocks)==24
        first=ds['train'][0]
        ids=tok(first['prompt']+first['chosen'],return_tensors='pt',add_special_tokens=False).input_ids.to(opt.device)
        model.eval()
        with torch.no_grad():
            def anchor():
                return model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1].float()
            stock=anchor()
            for block in blocks:block.chunk_gated_delta_rule=chunk_rule
            fast=anchor()
            print('stock/accelerated finite logits',int(stock.isfinite().sum()),int(fast.isfinite().sum()),'of',stock.numel(),flush=True)
            assert stock.isfinite().all() and fast.isfinite().all()
            print('stock/accelerated first-pair logits max and relative error, top tokens',
                  (stock-fast).abs().max().item(),((stock-fast).norm()/stock.norm()).item(),
                  stock.argmax().item(),fast.argmax().item(),flush=True)
    tok.padding_side='right'
    model.load_adapter(str(opt.adapter),adapter_name='reference',is_trainable=False)
    model.set_adapter('default')
    ref=get_peft_model_state_dict(model,adapter_name='reference')
    assert all(torch.equal(v.cpu(),ref[k].cpu()) for k,v in get_peft_model_state_dict(model).items())
    model.config.use_cache=False
    config=DPOConfig(output_dir=str(opt.output),beta=opt.beta,learning_rate=opt.lr,loss_type='sigmoid',
        seed=3407,data_seed=3407,per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=opt.accum,gradient_checkpointing=opt.checkpointing,precompute_ref_log_probs=True,
        model_adapter_name='default',ref_adapter_name='reference',max_length=2048,max_prompt_length=2048,
        num_train_epochs=opt.epochs,max_steps=opt.steps,eval_strategy='no',
        warmup_steps=0,logging_steps=1,report_to='none',disable_tqdm=True,bf16=False,fp16=False,
        save_strategy='steps',save_steps=10,save_total_limit=2,optim='adamw_torch',dataloader_pin_memory=False)
    class FiniteGradients(TrainerCallback):
        def on_pre_optimizer_step(self,args,state,control,model,**kwargs):
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not torch.stack([g.isfinite().all() for g in grads]).all().item():
                raise FloatingPointError(f'Nonfinite or absent gradient at step {state.global_step}')

    model.warnings_issued={}
    trainer=PlantDPOTrainer(model=model,processing_class=tok,callbacks=[FiniteGradients],train_dataset=ds['train'],eval_dataset=ds['validation'],args=config)
    initial=trainer.evaluate()
    assert abs(initial['eval_loss']-0.693147)<0.02,initial
    previous=last_checkpoint(opt.output)
    trainer.train(resume_from_checkpoint=previous)
    final=trainer.evaluate()
    dest=opt.output/'adapter'
    model.set_adapter('default')
    model.peft_config['default'].base_model_name_or_path='Qwen/Qwen3.5-4B'
    model.peft_config['default'].revision=json.loads((opt.adapter/'adapter_config.json').read_text())['revision']
    model.save_pretrained(dest,selected_adapters=['default'],safe_serialization=True)
    tok.save_pretrained(dest)
    state=load_file(str(dest/'adapter_model.safetensors'))
    original=load_file(str(opt.adapter/'adapter_model.safetensors'))
    reference=get_peft_model_state_dict(model,adapter_name='reference')
    assert reference.keys()==original.keys() and all(torch.equal(v.cpu(),original[k]) for k,v in reference.items())
    assert state.keys()==original.keys() and all(torch.isfinite(v).all() for v in state.values())
    assert any(not torch.equal(v,original[k]) for k,v in state.items())
    trainer.state.save_to_json(str(opt.output/'trainer_state.json'))
    (opt.output/'metrics.json').write_text(json.dumps(dict(initial=initial,final=final,beta=opt.beta,lr=opt.lr,
        chunk_implementation=opt.chunk_implementation,steps=trainer.state.global_step,train_rows=len(ds['train']),validation_rows=len(ds['validation'])),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['generate','train'])
    p.add_argument('--device',choices=['mps','cuda'],default='mps')
    p.add_argument('--base',default='/tmp/plant-rk2-qwen4b')
    p.add_argument('--adapter',type=Path,default=SFT)
    p.add_argument('--questions',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',type=Path)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--tokens',type=int)
    p.add_argument('--steps',type=int,default=-1)
    p.add_argument('--epochs',type=float,default=1)
    p.add_argument('--accum',type=int,default=4)
    p.add_argument('--beta',type=float,default=.1)
    p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--checkpointing',action='store_true')
    p.add_argument('--chunk-implementation',choices=['transformers','doubling'],default='transformers')
    opt=p.parse_args()
    model,tok=load(opt.base,opt.adapter,opt.action=='train',opt.device)
    if opt.action=='generate':generate(opt,model,tok,json.loads(CONFIG.read_text()))
    else:train(opt,model,tok)
