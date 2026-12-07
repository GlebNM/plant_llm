import json, time, zipfile
from pathlib import Path
import torch
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration,LogitsProcessor,LogitsProcessorList,set_seed
run_dir=Path('/content')
adapter_dir=run_dir/'adapter'
if not (run_dir/'pilot.zip').exists():
    with (run_dir/'pilot.zip').open('wb') as bundle:
        for part in sorted(run_dir.glob('pilotpart*')):
            bundle.write(part.read_bytes())
with zipfile.ZipFile(run_dir/'pilot.zip') as archive: archive.extractall(run_dir)
config=json.loads((run_dir/'config.json').read_text())
assert 'T4' in torch.cuda.get_device_name()
questions=[]
seed_by_id={}
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--start',type=int,default=0)
parser.add_argument('--end',type=int,required=True)
parser.add_argument('--batch-size',type=int,choices=[1,2,4],default=4)
args=parser.parse_args()
for index,line in enumerate((run_dir/'questions.jsonl').read_text().splitlines()):
    if not args.start <= index < args.end: continue
    item=json.loads(line)
    for variant in (1,2):
        row=dict(item,id=item['id']+'/'+str(variant))
        questions.append(row)
        seed_by_id[row['id']]=3407+(24+index)*2+variant
load_started = time.perf_counter()
torch.cuda.reset_peak_memory_stats()
tokenizer = AutoTokenizer.from_pretrained(
    config["model_id"], revision=config["model_revision"], token=False
)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    config["model_id"],
    revision=config["model_revision"],
    dtype=torch.float16,
    device_map={"": 0},
    attn_implementation=config["attention_implementation"],
    use_safetensors=True,
    token=False,
)
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

model = PeftModel.from_pretrained(
    model, str(adapter_dir), is_trainable=False,
    key_mapping={r"^model\.layers\.": "model.language_model.layers."},
)
saved = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
loaded = {key.replace(".model.language_model.layers.", ".model.layers."): value for key, value in get_peft_model_state_dict(model).items()}
assert loaded.keys() == saved.keys()
assert all(torch.equal(loaded[key].detach().cpu(), saved[key]) for key in saved)
verified_adapter_tensors = len(saved)
del saved, loaded
model.generation_config.eos_token_id = config["eos_token_id"]
model.eval()
class PresencePenalty(LogitsProcessor):
    def __init__(self, penalty, prompt_length):
        self.penalty = penalty
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_length:]
        if generated.numel():
            seen = torch.zeros_like(scores, dtype=torch.bool)
            seen.scatter_(1, generated, True)
            scores = scores - seen.to(scores.dtype) * self.penalty
        return scores


answers_path = run_dir / "answers.jsonl"
answers = [json.loads(line) for line in answers_path.read_text().splitlines()] if answers_path.exists() else []
if len({row["id"] for row in answers}) != len(answers):
    raise ValueError("Duplicate question IDs in saved answers.")


class RowSampling(LogitsProcessor):
    def __init__(self, seeds, device):
        self.rng = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]

    def __call__(self, input_ids, scores):
        assert len(self.rng) == scores.shape[0]
        probabilities = scores.softmax(dim=-1)
        draws = [torch.multinomial(row, 1, generator=rng)
                 for row, rng in zip(probabilities.split(1), self.rng)]
        return torch.zeros_like(scores).scatter_(1, torch.cat(draws), 1.0)


def generate_group(group):
    conversations = [[{'role':'system','content':config['system_prompt']},
                      {'role':'user','content':r['question']}] for r in group]
    prompts = [tokenizer.apply_chat_template(m, tokenize=False, enable_thinking=False, add_generation_prompt=True)
               for m in conversations]
    inputs = tokenizer(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda:0')
    prompt_width = inputs.input_ids.shape[1]
    assert len({r['question'] for r in group}) == len(group)
    assert prompt_width <= config['max_input_tokens']
    for i, prompt in enumerate(prompts):
        assert inputs.input_ids[i, inputs.attention_mask[i].bool()].tolist() == tokenizer.encode(prompt,add_special_tokens=False)
    seeds = [seed_by_id[row['id']] for row in group]

    def sample(self,input_ids,logits_processor,stopping_criteria,generation_config,**model_kwargs):
        logits_processor.append(RowSampling(seeds, input_ids.device))
        generation_config.do_sample = False
        return self._sample(input_ids,logits_processor,stopping_criteria,generation_config,**model_kwargs)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    set_seed(seeds[0])
    with torch.inference_mode():
        output = model.generate(**inputs, **config['generation'],
            custom_generate=sample if len(group)>1 else None,
            logits_processor=LogitsProcessorList([PresencePenalty(config['presence_penalty'], prompt_width)]),
            pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    records = []
    for i,row in enumerate(group):
        tokens = output[i,prompt_width:]
        stops = torch.where(tokens==config['eos_token_id'])[0]
        if len(stops):
            stop = stops[0].item()+1
            assert (tokens[stop:]==tokenizer.pad_token_id).all()
            tokens = tokens[:stop]
        raw = tokenizer.decode(tokens,skip_special_tokens=False)
        answer = tokenizer.decode(tokens,skip_special_tokens=True).strip()
        assert answer
        record = dict(id=row['id'],question=row['question'],messages=conversations[i],rendered_prompt=prompts[i],
            answer=answer,raw_response=raw,generation_seed=seeds[i],input_tokens=int(inputs.attention_mask[i].sum()),
            output_tokens=len(tokens),batch_seconds=elapsed,batch_members=[r['id'] for r in group],
            finish_reason='eos' if len(stops) else 'length',thinking_markers='<think>' in raw or '</think>' in raw,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        if len(group)==1:
            record.update(elapsed_seconds=elapsed,tokens_per_second=len(tokens)/elapsed)
        records.append(record)
    with answers_path.open('a') as f:
        f.write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    print(f'{len(records)} answers: {elapsed:.1f} s',flush=True)


tokenizer.padding_side='left'
done = {r['id'] for r in answers}
if args.batch_size>1:
    logits = torch.arange(64,device='cuda').float().repeat(2,1)/16
    combined = RowSampling([41,56], logits.device)
    singles = [RowSampling([seed], logits.device) for seed in (41,56)]
    for _ in range(4):
        assert torch.equal(combined(None,logits), torch.cat([f(None,row) for f,row in zip(singles,logits.split(1))]))
for start in range(0,len(questions),2*args.batch_size):
    chunk=questions[start:start+2*args.batch_size]
    for variant in (0,1):
        group=[r for r in chunk[variant::2] if r['id'] not in done]
        if group:generate_group(group)
