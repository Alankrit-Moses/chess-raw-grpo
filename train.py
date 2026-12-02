"""Standard sampled GRPO; no beam search or expert move injection."""
import argparse
import json
import os
import random
import statistics
from pathlib import Path

from core import paths, read_rows, prompt, reward, metrics, original_reward


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True, help='chess-datasets root')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--positions-per-step', type=int, default=12)
    p.add_argument('--group-size', type=int, default=16)
    p.add_argument('--temperature', type=float, default=1.)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--save-every', type=int, default=50)
    p.add_argument('--vllm-mem', type=float, default=.25)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume', default=None, help='Explicit checkpoint path')
    p.add_argument('--wandb', action='store_true')
    p.add_argument('--stop-on-collapse', action='store_true')
    p.add_argument('--no-vllm', action='store_true', help='Use trainer generation instead')
    p.add_argument('--reward', choices=['raw','original'], default='raw')
    a = p.parse_args()
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    rank = int(os.getenv('RANK', '0'))
    world = int(os.getenv('WORLD_SIZE', '1'))
    if a.positions_per_step % world or a.positions_per_step % 2 or a.group_size < 2:
        p.error('positions-per-step must be even and divisible by world size; group-size >= 2')
    ga = a.positions_per_step // world
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if not a.resume and (out/'config.json').exists():
            raise RuntimeError('Output already contains a run; choose new directory or --resume')
        (out/'config.json').write_text(json.dumps(vars(a), indent=2))
    rng = random.Random(a.seed)
    source, test = paths(a.data)
    test_fens = {' '.join(r['fen'].split()[:4]) for f in test for r in read_rows(f)}
    lookup, buckets, seen = {}, [], set()
    for f in source:
        bucket = []
        for row in read_rows(f):
            key = ' '.join(row['fen'].split()[:4])
            if key in test_fens or key in seen:
                continue
            seen.add(key)
            rid = str(len(lookup))
            lookup[rid] = row
            bucket.append({'prompt': prompt(row['fen']), 'row_id': rid})
        if not bucket:
            raise RuntimeError(f'No training rows: {f}')
        buckets.append(bucket)
    def cycle(rows):
        while True:
            order = rows.copy(); rng.shuffle(order); yield from order
    games, puzzles = map(cycle, buckets)
    schedule = []
    for _ in range(a.steps + 1):
        block = [next(games) for _ in range(a.positions_per_step//2)] + [next(puzzles) for _ in range(a.positions_per_step//2)]
        rng.shuffle(block); schedule.extend(block)
    if rank == 0:
        print(f'Loaded {list(map(len,buckets))} game/puzzle rows; {world} ranks; {ga} accumulation steps', flush=True)
    def chess_reward(completions, row_id, **kw):
        results = []
        for c, rid in zip(completions, row_id):
            r = lookup[rid]
            if a.reward == 'raw':
                results.append(reward(r, c))
            else:
                results.append(original_reward(r,c))
        return results
    def legal_rate(completions, row_id, **kw):
        return [float(metrics(lookup[r], c)['legal']) for c,r in zip(completions,row_id)]
    def best_rate(completions, row_id, **kw):
        return [float(metrics(lookup[r], c)['match']) for c,r in zip(completions,row_id)]
    class Log(TrainerCallback):
        def __init__(self): self.zeros=[]; self.ent=[]
        def on_log(self,args,state,control,logs=None,**kw):
            if not logs: return
            if rank == 0:
                with open(out/'metrics.jsonl','a') as f: f.write(json.dumps({'step':state.global_step, **logs})+'\n')
            if 'frac_reward_zero_std' in logs: self.zeros.append(logs['frac_reward_zero_std'])
            if 'entropy' in logs: self.ent.append(logs['entropy'])
            collapse = (len(self.zeros)>=20 and statistics.mean(self.zeros[-20:])>.6) or (len(self.ent)>=40 and statistics.mean(self.ent[-20:])<.4*statistics.mean(self.ent[:20]))
            if collapse:
                if rank==0: print('COLLAPSE WARNING',flush=True)
                if a.stop_on_collapse: control.should_training_stop=True
    cfg = GRPOConfig(output_dir=str(out), max_steps=a.steps, learning_rate=a.lr,
        lr_scheduler_type='constant_with_warmup', warmup_steps=10,
        per_device_train_batch_size=a.group_size, gradient_accumulation_steps=ga,
        steps_per_generation=ga, num_generations=a.group_size, max_completion_length=32,
        temperature=a.temperature, top_p=1., top_k=0, beta=0., reward_weights=[1.,0.,0.],
        scale_rewards='group', chat_template_kwargs={'enable_thinking':False},
        model_init_kwargs={'dtype':torch.bfloat16,'attn_implementation':'sdpa'},
        use_vllm=not a.no_vllm, vllm_mode='colocate', vllm_gpu_memory_utilization=a.vllm_mem,
        vllm_max_model_length=4096, optim='adamw_torch_fused', bf16=True,
        gradient_checkpointing=True, logging_steps=1, save_strategy='steps',
        save_steps=a.save_every, save_total_limit=3, save_only_model=False,
        report_to=['wandb'] if a.wandb else 'none', seed=a.seed, shuffle_dataset=False)
    tok = AutoTokenizer.from_pretrained(a.model)
    trainer = GRPOTrainer(model=a.model, args=cfg, train_dataset=Dataset.from_list(schedule),
        reward_funcs=[chess_reward,legal_rate,best_rate], processing_class=tok, callbacks=[Log()])
    trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(str(out/'final'))

if __name__ == '__main__': main()
