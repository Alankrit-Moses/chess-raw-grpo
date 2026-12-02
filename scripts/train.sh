#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?Set MODEL to the answer-only SFT checkpoint}"
: "${DATA:?Set DATA to chess-datasets directory}"
: "${OUT:?Set OUT to a new run directory}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 NCCL_NVLS_ENABLE=0 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --main_process_port 0 --mixed_precision bf16 --dynamo_backend no train.py --model "$MODEL" --data "$DATA" --out "$OUT" "$@"
