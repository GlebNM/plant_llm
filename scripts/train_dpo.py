import argparse
import json
from pathlib import Path

if __name__ == '__main__':
    import unsloth
import torch
from datasets import load_dataset
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from trl import DPOConfig, DPOTrainer

def last_checkpoint(directory):
    checkpoints = sorted(directory.glob('checkpoint-[0-9]*'), key=lambda p: int(p.name.split('-')[-1]), reverse=True)
    for path in checkpoints:
        files = ['adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json']
        if all((path/name).is_file() and (path/name).stat().st_size for name in files):
            step = int(path.name.split('-')[-1])
            try:
                saved_step=json.loads((path/'trainer_state.json').read_text())['global_step']
            except (ValueError, KeyError, OSError):
                continue
            if saved_step == step:
                return str(path)
    return None


class PlantDPOTrainer(DPOTrainer):
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model)
        policy = self.model if model is None else model
        saved = load_file(str(Path(resume_from_checkpoint)/'adapter_model.safetensors'))
        set_peft_model_state_dict(policy, saved, adapter_name='default')
        policy.set_adapter('default')
        loaded = get_peft_model_state_dict(policy, adapter_name='default')
        assert loaded.keys()==saved.keys() and all(torch.equal(v.cpu(), saved[k]) for k,v in loaded.items())

def main():
    from unsloth import FastLanguageModel
    parser=argparse.ArgumentParser()
    for name in ['data','adapter','out']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--beta',type=float,required=True)
    parser.add_argument('--lr',type=float,required=True)
    parser.add_argument('--steps',type=int,default=-1)
    parser.add_argument('--epochs',type=float,default=1)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((args.adapter/'adapter_config.json').read_text())
    model,tokenizer=FastLanguageModel.from_pretrained(model_name=cfg['base_model_name_or_path'],revision=cfg['revision'],
        use_exact_model_name=True,max_seq_length=2048,load_in_4bit=False,load_in_16bit=True,
        full_finetuning=False,text_only=True,use_gradient_checkpointing='unsloth')
    model=FastLanguageModel.get_peft_model(model,r=16,lora_alpha=16,lora_dropout=0,bias='none',
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        random_state=3407,use_gradient_checkpointing='unsloth')
    weights=load_file(str(args.adapter/'adapter_model.safetensors'))
    set_peft_model_state_dict(model,weights,adapter_name='default')
    model.load_adapter(str(args.adapter),adapter_name='reference',is_trainable=False)
    model.set_adapter('default')
    def verify(adapter,source):
        actual=get_peft_model_state_dict(model,adapter_name=adapter)
        assert actual.keys()==source.keys()
        assert all(torch.equal(actual[k].detach().cpu(),v) for k,v in source.items())
    verify('default',weights)
    verify('reference',weights)
    model.peft_config['default'].revision=cfg['revision']
    tokenizer.eos_token='<|im_end|>'
    assert tokenizer.eos_token_id==248046
    ds=load_dataset('json',data_files={k:str(args.data/f'{k}.jsonl') for k in ('train','validation')})
    def render(row):
        prompt=tokenizer.apply_chat_template(row['prompt'],tokenize=False,enable_thinking=False,add_generation_prompt=True)
        branches={k:row[k][0]['content'] for k in ('chosen','rejected')}
        for answer in branches.values():
            assert len(tokenizer.encode(prompt,add_special_tokens=False))+len(tokenizer.encode(answer,add_special_tokens=False))+1<=2048
        return dict(prompt=prompt,**branches)
    ds=ds.map(render,remove_columns=ds['train'].column_names)
    config=DPOConfig(output_dir=str(args.out),beta=args.beta,learning_rate=args.lr,loss_type='sigmoid',
        warmup_steps=0,dataset_num_proc=1,seed=3407,data_seed=3407,per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,gradient_checkpointing=True,precompute_ref_log_probs=True,
        model_adapter_name='default',ref_adapter_name='reference',max_length=2048,max_prompt_length=2048,
        num_train_epochs=args.epochs,max_steps=args.steps,eval_strategy='steps',eval_steps=10,
        logging_steps=1,report_to='none',disable_tqdm=True,bf16=False,fp16=False,
        save_strategy='steps' if args.steps==-1 else 'no',save_steps=25,save_total_limit=2,optim='adamw_8bit')
    trainer=PlantDPOTrainer(model=model,processing_class=tokenizer,train_dataset=ds['train'],eval_dataset=ds['validation'],args=config)
    initial=trainer.evaluate()
    assert abs(initial['eval_loss']-0.693147)<0.02,initial
    trainer.train(resume_from_checkpoint=last_checkpoint(args.out) if args.steps==-1 else None)
    final=trainer.evaluate()
    verify('reference',weights)
    state=get_peft_model_state_dict(model,adapter_name='default')
    assert all(v.isfinite().all() for v in state.values())
    assert any(not torch.equal(v.cpu(),weights[k]) for k,v in state.items())
    model.save_pretrained(str(args.out/'adapter'),selected_adapters=['default'],safe_serialization=True)
    tokenizer.save_pretrained(str(args.out/'adapter'))
    verify('default',load_file(str(args.out/'adapter/adapter_model.safetensors')))
    model.load_adapter(str(args.out/'adapter'),adapter_name='saved_check',is_trainable=False)
    verify('saved_check',load_file(str(args.out/'adapter/adapter_model.safetensors')))
    trainer.save_state()
    (args.out/'metrics.json').write_text(json.dumps(dict(initial=initial,final=final,beta=args.beta,lr=args.lr,
        train_rows=len(ds['train']),validation_rows=len(ds['validation']),steps=trainer.state.global_step,peak_gib=torch.cuda.max_memory_reserved()/2**30),indent=2))
if __name__=='__main__':main()
