import json, time, zipfile
from pathlib import Path
import torch
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration,LogitsProcessor,LogitsProcessorList,set_seed
import argparse
parser=argparse.ArgumentParser()
for name in ['config','adapter','sft','out']:
    parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args()
run_dir=args.out
run_dir.mkdir(exist_ok=True,parents=True)
adapter_dir=args.adapter
config=json.loads(args.config.read_text())
assert 'T4' in torch.cuda.get_device_name()
reference={r['id']:r for r in map(json.loads,args.sft.read_text().splitlines())}
assert len(reference)==300
questions=[{'id':k,'question':v['question']} for k,v in reference.items()]
seed_by_id={k:v['generation_seed'] for k,v in reference.items()}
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


def answer_question(row):
    if row["id"] in {answer["id"] for answer in answers}:
        return
    seed = seed_by_id[row["id"]]
    set_seed(seed)
    messages = [
        {"role": "system", "content": config["system_prompt"]},
        {"role": "user", "content": row["question"]},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    input_length = inputs["input_ids"].shape[1]
    if input_length > config["max_input_tokens"]:
        raise ValueError(f"Question {row['id']} exceeds the input token limit.")
    original=reference[row["id"]]
    assert messages==original["messages"] and prompt==original["rendered_prompt"] and input_length==original["input_tokens"]
    penalty = PresencePenalty(config["presence_penalty"], input_length)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            **config["generation"],
            logits_processor=LogitsProcessorList([penalty]),
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    generated = output[0, input_length:]
    raw_response = tokenizer.decode(generated, skip_special_tokens=False)
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    finished = bool(generated.numel() and generated[-1].item() in eos_ids)
    answer = {
        "id": row["id"],
        "question": row["question"],
        "messages": messages,
        "rendered_prompt": prompt,
        "answer": tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "raw_response": raw_response,
        "generation_seed": seed,
        "input_tokens": input_length,
        "output_tokens": generated.numel(),
        "elapsed_seconds": elapsed,
        "tokens_per_second": generated.numel() / elapsed,
        "finish_reason": "eos" if finished else "length",
        "thinking_markers": "<think>" in raw_response or "</think>" in raw_response,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    with answers_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(answer, ensure_ascii=False) + "\n")
    answers.append(answer)
    print(f"{len(answers)}/{len(questions)} {row['id']}: {answer['output_tokens']} tokens, {elapsed:.1f} s, {answer['finish_reason']}", flush=True)

for row in questions: answer_question(row)
