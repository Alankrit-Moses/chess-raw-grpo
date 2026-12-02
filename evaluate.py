"""Greedy answer-only evaluation with the same compact prompts as training."""
import argparse
import json
import statistics
from pathlib import Path
from core import paths, read_rows, prompt, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--gpu-mem', type=float, default=.8)
    a = p.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=a.gpu_mem)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in paths(a.data)[1]:
        rows = list(read_rows(path))
        if a.limit: rows=rows[:a.limit]
        prompts = [tok.apply_chat_template(prompt(r['fen']), tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
        outputs = llm.generate(prompts, SamplingParams(temperature=0., max_tokens=32))
        records = []
        for row, gen in zip(rows, outputs):
            text = gen.outputs[0].text
            records.append({'id':row.get('id'), 'fen':row['fen'], 'text':text, 'tokens':len(gen.outputs[0].token_ids), 'truncated':gen.outputs[0].finish_reason == 'length', **metrics(row,text)})
        if not records: raise ValueError(f'No evaluation rows in {path}')
        keys = set().union(*(r.keys() for r in records)) - {'id','fen','text'}
        result = {k: statistics.mean(r[k] for r in records if k in r) for k in keys}
        result.update(n=len(records), illegal=1-result['legal'], n_legal=sum(r['legal'] for r in records))
        summary[path.stem]=result
        with open(out/(path.stem+'.jsonl'),'w') as f:
            for r in records: f.write(json.dumps(r)+'\n')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
