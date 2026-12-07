import argparse
import json
import random
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.utils import load_model
from transformers import AutoTokenizer
from dpo_pairs import read

TRAIN = Path('data/runs/plant_care_train_1000')
SFT = TRAIN/'20261104_121327_qwen35_4b_lora_epoch1/adapter'
CONFIG = Path('data/runs/plant_care_pilot/20261104_132617_qwen35_4b_lora_nonthinking/config.json')

def load(base, adapter):
    model,_=load_model(base,lazy=True)
    params=dict(tree_flatten(model.parameters()))
    weights={k:v.astype(mx.float16) if model.cast_predicate(k) else v for k,v in params.items()}
    tensors=mx.load(str(adapter/'adapter_model.safetensors'))
    settings=json.loads((adapter/'adapter_config.json').read_text())
    assert settings['r']==16 and settings['lora_alpha']==16 and not settings['use_dora']
    seen=set()
    for key in tensors:
        if not key.endswith('.lora_A.weight'):continue
        other=key.replace('.lora_A.weight','.lora_B.weight')
        name='language_model.'+key.removeprefix('base_model.model.').removesuffix('.lora_A.weight')+'.weight'
        a,b=tensors[key],tensors[other]
        assert a.shape[0]==b.shape[1]==16 and weights[name].shape==(b.shape[0],a.shape[1])
        weights[name]=(weights[name].astype(mx.float32) + b.astype(mx.float32) @ a.astype(mx.float32)).astype(mx.float16)
        seen.update((key,other))
    assert seen==set(tensors) and len(seen)==256
    model.load_weights(list(weights.items()),strict=True)
    del params,weights,tensors
    mx.eval(model.parameters())
    tok=AutoTokenizer.from_pretrained(base)
    assert tok.convert_tokens_to_ids('<|im_end|>')==248046
    return model,tok

def row_sampling(seed, prompt_length, config):
    rng=random.Random(seed)
    options=config['generation']
    def penalty(history,logits):
        history=history.reshape(-1)[prompt_length:]
        logits=logits.astype(mx.float32)
        if history.size:
            logits[:,history]=logits[:,history]-config['presence_penalty']
        return logits
    def sample(logp):
        k=options['top_k']
        inds=mx.argpartition(-logp,k-1,axis=-1)[:,:k]
        values=mx.take_along_axis(logp,inds,axis=-1)
        order=mx.argsort(-values,axis=-1)
        inds=mx.take_along_axis(inds,order,axis=-1)
        values=mx.take_along_axis(values,order,axis=-1)
        p=mx.softmax(values/options['temperature'],axis=-1)
        p=mx.where(mx.cumsum(p,axis=-1)-p>=options['top_p'],0,p)
        cdf=mx.cumsum(p/mx.sum(p,axis=-1,keepdims=True),axis=-1)
        index=mx.minimum(mx.sum(cdf<rng.random(),axis=-1,keepdims=True),k-1)
        return mx.take_along_axis(inds,index,axis=-1).reshape(-1)
    return sample,penalty

def run(opt):
    cfg=json.loads(CONFIG.read_text())
    print('base',opt.base,'adapter',opt.adapter,'batch',opt.batch,'max tokens',opt.tokens,flush=True)
    model,tok=load(opt.base,opt.adapter)
    rows=read(opt.questions)
    assert len({r['id'] for r in rows})==len(rows)
    previous={r['id'] for r in read(opt.output)} if opt.output.exists() else set()
    for pos in range(0,len(rows),opt.batch):
        group=rows[pos:pos+opt.batch]
        if all(r['id'] in previous for r in group):continue
        msgs=[r.get('messages') or [dict(role='system',content=cfg['system_prompt']),dict(role='user',content=r['question'])] for r in group]
        prompts=[tok.apply_chat_template(m,tokenize=False,enable_thinking=False,add_generation_prompt=True) for m in msgs]
        ids=[tok.encode(p,add_special_tokens=False) for p in prompts]
        if opt.check:
            logits=model(mx.array([ids[0]]))[0,-1,:].astype(mx.float32)
            best=logits.argmax().item()
            print(group[0]['id'],tok.convert_ids_to_tokens(best),logits.max().item(),'finite',mx.isfinite(logits).all().item(),flush=True)
            return
        sampling=[row_sampling(r['generation_seed'],len(seq),cfg) for r,seq in zip(group,ids)]
        engine=BatchGenerator(model,stop_tokens=[[248046]],max_tokens=opt.tokens,
                              prefill_batch_size=len(group),completion_batch_size=len(group))
        uids=engine.insert(ids,samplers=[s for s,p in sampling],logits_processors=[[p] for s,p in sampling])
        generated={u:[] for u in uids};done={}
        started=time.monotonic()
        while res:=engine.next_generated():
            for record in res:
                generated[record.uid].append(record.token)
                if record.finish_reason:done[record.uid]=record.finish_reason
        engine.close()
        assert set(done)==set(uids)
        elapsed=time.monotonic()-started
        with opt.output.open('a') as f:
            for n,(r,u) in enumerate(zip(group,uids)):
                if r['id'] in previous:continue
                seq=generated[u];ended=seq[-1]==248046
                assert ended==(done[u]=='stop')
                result=dict(id=r['id'],question=r['question'],messages=msgs[n],rendered_prompt=prompts[n],
                            generation_seed=r['generation_seed'],answer=tok.decode(seq,skip_special_tokens=True).strip(),
                            raw_response=tok.decode(seq,skip_special_tokens=False),input_tokens=len(ids[n]),
                            output_tokens=len(seq),max_new_tokens=opt.tokens,finish_reason='eos' if ended else 'length',
                            adapter=str(opt.adapter),batch_seconds=elapsed,batch_members=[a['id'] for a in group],backend='mlx-fp16')
                print(json.dumps(result,ensure_ascii=False),file=f)
        print('batch',pos,len(group),'seconds',round(elapsed,2),'generated',sum(map(len,generated.values())),flush=True)
        mx.clear_cache()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=Path('/tmp/plant-rk2-qwen4b'))
    parser.add_argument('--adapter',type=Path,default=SFT)
    parser.add_argument('--questions',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--tokens',type=int,default=512)
    parser.add_argument('--check',action='store_true')
    run(parser.parse_args())
