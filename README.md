# Chess Raw GRPO

Standalone experiment: continue the existing Qwen3.5-4B answer-only SFT checkpoint with standard sampled GRPO. No SFT, no Stockfish process, no explicit reasoning, no beam search in this first experiment.

## Data and checkpoint

Use the actual directory exported by your colleague:

```
chess-datasets/
  rl/games_rl.jsonl
  rl/puzzles_rl.jsonl
  test/rated_puzzles.jsonl
  test/themed_puzzles.jsonl
  test/game_positions.jsonl
  sft/...                         # not used
```

The input schema is inferred from the original `chess-grpo-main.zip` snapshot, commit `72cf07ba0782dcaf7ee5e81ca43b1e89ee62b7ff`, and the accompanying dataset README. Each RL/test row must have `fen`, `best_uci`, and `move_scores` (a map from UCI move to `{"cp": number, "mate": integer or null}`). Puzzle rows additionally have `solution` and optionally `any_mate`/`mate_in_1`. Scores must be from the original side-to-move perspective, as in upstream `_entry`. The data inspector checks full legal-move coverage and score bounds. No legal move is silently assigned an illegal reward because of missing data. Positions with only one legal move are retained. Terminal positions are excluded. Duplicate FENs (first four fields) and FEN overlaps with the test sets are excluded from training; no correctness filter is applied.

Use the **answer-only compact-prompt checkpoint**, not the full-trace checkpoint. The exact prompt is reconstructed using FEN, piece positions, and space-separated legal UCI moves, matching the original compact prompt. The chat template sets `enable_thinking=False`. The answer is `FINAL_ANSWER: e2e4` (underscore). A strict full-answer regex enforces this; whitespace is allowed, extra text is not. This is stricter than the original parser, which accepted reasoning before the final answer. No constrained decoding.

## Environment

Recommended: activate the same CUDA/vLLM/TRL environment used for the original 4B answer-only run. `requirements.txt` records upstream lock versions for the Python training packages. It is **not** a complete GPU environment lock; the exact vLLM/CUDA combination was not present in the supplied archive. Do not blindly upgrade a working cluster environment. Check:

```bash
python -c 'import torch, transformers, trl, vllm, accelerate, chess; print(torch.__version__, transformers.__version__, trl.__version__, vllm.__version__, accelerate.__version__); print(torch.cuda.device_count())'
```

Two H100s on one node; launch from within the existing SLURM allocation, with both GPUs visible. Set absolute paths:

```bash
export MODEL=/absolute/path/to/answer-only-checkpoint
export DATA=/absolute/path/to/chess-datasets
export OUT=/absolute/path/to/runs/raw-grpo-smoke
python inspect_data.py --data "$DATA"
python -m unittest discover -s tests -v
```

Run a small baseline eval first (one GPU; outside the training process):

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --model "$MODEL" --data "$DATA" --out "$OUT/baseline" --limit 50
```

Smoke test:

```bash
bash scripts/train.sh --steps 4 --save-every 2
```

Then start a new full run from the ORIGINAL SFT checkpoint (not the smoke checkpoint):

```bash
export OUT=/absolute/path/to/runs/raw-grpo-800
bash scripts/train.sh --steps 800 --save-every 50
```

Optional `--wandb` uses your already configured W&B login. Default logging is local. If colocated vLLM OOMs, try `--vllm-mem 0.20` or `--no-vllm` (slower). If necessary use `--positions-per-step 4` to reduce rollout batch size; the default is 12 positions (6 games + 6 puzzles), 16 completions per position, 6 accumulation microsteps on 2 GPUs. Changes to batch size should be recorded in comparisons.

## Reward and training

- 16 independent autoregressive samples, temperature 1, 32 completion tokens, no beam or legal constraints.
- Raw centipawns for legal moves. The supplied source stores explicit mate distance separately (its original cp field uses mate_score=10000); map mate to signed `32000 - abs(mate)`. Reject ambiguous zero mate or out-of-range scores instead of guessing. Illegal/malformed: -32001. No sigmoid, clipping, best-score cap, puzzle bonus or other shaping in the raw training reward.
- TRL GRPO, group reward scaling, beta=0, BF16 full-parameter training, LR 1e-6, constant with 10-step warmup.
- Logs `metrics.jsonl` including reward, zero-variance fraction, entropy and legality/best-move rates (the latter are zero-weight diagnostic rewards). Collapse thresholds produce warnings by default; `--stop-on-collapse` enables early stopping. Equal-reward groups have zero reward-based advantage; no fallback injection.
- `--reward original` provides a control using the old win-probability quality + puzzle bonus formula, but retains our strict parser, unfiltered data and other current settings; it is not an exact reproduction of the published run.

Checkpoints include optimizer and trainer state. Only the latest three periodic checkpoints are kept, plus `final`. Resume explicitly using the same arguments, data and original model path:

```bash
bash scripts/train.sh --steps 800 --save-every 50 --resume "$OUT/checkpoint-100"
```

Replace checkpoint-100 with an existing saved checkpoint. The output directory is deliberately protected against accidental fresh runs. Resume across different software or dataset versions is not validated.

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --model "$MODEL" --data "$DATA" --out "$OUT/eval-sft"
CUDA_VISIBLE_DEVICES=0 python evaluate.py --model "$OUT/final" --data "$DATA" --out "$OUT/eval-final"
```

The evaluator writes per-position predictions and `summary.json` for the three supplied test sets. Greedy generation, no reasoning, same prompts. Rates are fractions (multiply by 100 for percent); game score includes -1 for illegal answers, blunder and loss metrics are conditional on legal answers. Centipawn loss uses the original stored cp values for evaluation comparability (including original mate encoding), not the training reward. Puzzle success follows the supplied solution or any immediate mate where flagged. The stricter parser can differ from the original paper evaluation; run both models through this evaluator for a fair comparison. The test sets are for final comparisons, not hyperparameter selection; obtain a separate validation split for tuning. Full-game Elo evaluation is not included in this first standalone version.

## Provenance and verification

Prompt format, data schema, schedule and trainer configuration were informed by the supplied original repository. The implementation is standalone, with no import from the original repo. No model or data files are packaged. The uploaded dataset README was available, not the actual JSONL data, so schema and runtime validation on the cluster remain necessary. CPU unit tests and syntax checks passed; CUDA/vLLM/TRL integration, exact prompt parity with the checkpoint tokenizer, and checkpoint resume have not been executed here. Start with the smoke run. No public GitHub repository has been created or pushed.
