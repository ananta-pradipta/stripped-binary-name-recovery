#!/bin/bash
#SBATCH --job-name=cs785-eval --account=account --partition=gpu --qos=standard
#SBATCH --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=06:00:00
#SBATCH --output=/path/to/workspace/punstrip/slurm/ctx_predict_random_excl_%j.out
cd /path/to/workspace/dh2
module load CUDA/12.6.0 2>/dev/null || true
source /path/to/env
export HF_HOME=/path/to/workspace/baselines/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
TAG=punstrip_ctxrandom_excl_v1; D=/path/to/workspace/punstrip/data_ctx/random_excl
test -d checkpoints/a4_$TAG/best || { echo "FATAL: checkpoint missing"; exit 1; }
python3 -u scripts/a4_predict.py checkpoints/a4_$TAG/best --tag $TAG --tiers --rows $D/val.jsonl $D/test.jsonl --max-src 1280 --bf16 --bs 32 2>&1 | grep --line-buffered -av "it/s"
rc=${PIPESTATUS[0]}; echo "EFFECT: predict $TAG rc=$rc $(ls -la results/a4_$TAG/val_test_eval.json 2>&1)"; exit $rc
