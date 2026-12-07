import argparse
import asyncio
import json
import hashlib
import fcntl
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.dpo import make_agent, INSTRUCTIONS, Behavior, Preference
from src.evaluation.runtime import Journal, REQUEST_SCOPE, make_model, transient_failure
from pydantic_ai.exceptions import UnexpectedModelBehavior

def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=tuple(INSTRUCTIONS))
    parser.add_argument('jobs')
    parser.add_argument('output',type=Path)
    parser.add_argument('--max-requests',type=int,help='Lower the physical request limit for this output journal.')
    parser.add_argument('--workers',type=int,choices=range(1,10),default=3)
    opt=parser.parse_args()
    jobs=read(opt.jobs)
    output_lock=opt.output.open('a')
    fcntl.flock(output_lock,fcntl.LOCK_EX)
    journal=Journal(opt.output.with_suffix('.sqlite'))
    phase=opt.output.stem
    limit = {'measure':360, 'rank':4000, 'targeted-rank':96 if len(jobs)<=96 else 360}[opt.kind]
    if opt.kind=='targeted-rank' and phase=='guided-labels':
        limit=220
    if opt.max_requests is not None:
        if not 0 < opt.max_requests <= limit:
            parser.error('--max-requests must be positive and within the phase limit')
        limit = opt.max_requests
    journal.set_budget(phase,limit,None)
    if len({j['key'] for j in jobs})!=len(jobs): raise ValueError('Duplicate job IDs')
    def signature(j):
        payload=[j['input'], INSTRUCTIONS[opt.kind], (Behavior if opt.kind=='measure' else Preference).model_json_schema()]
        return hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    existing={x['key']:x for x in read(opt.output)} if opt.output.exists() else {}
    for j in jobs:
        if j['key'] in existing and existing[j['key']].get('signature')!=signature(j):raise ValueError('Inputs or rubric changed; use a separate output file')
    done={r['key'] for r in read(opt.output)} if opt.output.exists() else set()
    queue=asyncio.Queue()
    for j in jobs:
        if j['key'] not in done:queue.put_nowait(j)
    model = make_model("gpt-6.2-sol", journal)
    agent = make_agent(opt.kind, model)
    async def worker():
        while not queue.empty():
            j=queue.get_nowait()
            scope = REQUEST_SCOPE.set((phase, j['key'], 30000))
            try:
                result=await agent.run(json.dumps(j['input'],ensure_ascii=False),deps=j['input'])
                row=dict(key=j['key'],signature=signature(j),output=result.output.model_dump(),provider="codex-subscription",usage=result.usage.__dict__)
                with opt.output.open('a') as f:print(json.dumps(row,ensure_ascii=False,default=str),file=f)
            except Exception as error:
                with opt.output.with_suffix('.errors.jsonl').open('a') as f:
                    print(json.dumps(dict(key=j['key'],error=type(error).__name__,reason=str(error)[:1000]),ensure_ascii=False),file=f)
                if not (isinstance(error,UnexpectedModelBehavior) or transient_failure(error)):raise
                with opt.output.open('a') as f:
                    print(json.dumps(dict(key=j['key'],signature=signature(j),output=None,technical_failure=type(error).__name__,provider="codex-subscription")),file=f)
            finally:
                REQUEST_SCOPE.reset(scope)
    try:
        finished = await asyncio.gather(*(worker() for _ in range(opt.workers)), return_exceptions=True)
        for item in finished:
            if isinstance(item, BaseException):
                raise item
    finally:
        await model.client.close()
        journal.close()
        output_lock.close()
if __name__=='__main__':asyncio.run(main())
