#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=gpu --qos=standard
#SBATCH --gres=gpu:a100:1 --exclude=n0001,n0002,n0089,n0091,n0026 --cpus-per-task=8 --mem=120G --time=1-04:00:00
#SBATCH --output=/project/hz79/_shared/cs785/dh2/slurm/stageA_%x_%j.out
# usage: sbatch --export=FOLD=f1,VARIANT=strings stageA_train.sbatch
cd /project/hz79/_shared/cs785/dh2
module load CUDA/12.6.0 2>/dev/null || true
source /home/adp232/phd-research-gpu-env/bin/activate
export HF_HOME=/project/hz79/_shared/cs785/baselines/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${FOLD:?}" "${VARIANT:?}"
TAG=stageA_${FOLD}_${VARIANT}; MODEL=/project/hz79/_shared/cs785/baselines/hf_local/codet5p-220m
D=results/stageA/$FOLD/$VARIANT
test -s $D/train.jsonl -a -s $D/val.jsonl -a -s $D/dev.jsonl || { echo "FATAL: $D/*.jsonl missing"; exit 1; }
echo "EFFECT: start $TAG train $(wc -l < $D/train.jsonl) val $(wc -l < $D/val.jsonl) dev $(wc -l < $D/dev.jsonl) commit $(git -C /project/hz79/_shared/cs785/dh2 rev-parse --short HEAD 2>/dev/null)"
if [ ! -d checkpoints/a4_$TAG/best ]; then
  python3 -u scripts/a4_train_codet5p.py --tag $TAG --model $MODEL --data-dir $D --bf16 --bs 4 --accum 8 --max-src 1280 --epochs 3 --eval-every 2000 --seed 42 2>&1 | grep --line-buffered -av "it/s"
  rc=${PIPESTATUS[0]}; echo "EFFECT: train rc=$rc $(ls -d checkpoints/a4_$TAG/best 2>&1)"; test $rc -eq 0 || exit $rc
fi
python3 -u scripts/a4_predict.py checkpoints/a4_$TAG/best --tag ${TAG}_dev --tiers --rows $D/dev.jsonl --max-src 1280 --bf16 --bs 32 2>&1 | grep --line-buffered -av "it/s"
rc=${PIPESTATUS[0]}; echo "EFFECT: predict rc=$rc $(ls results/a4_${TAG}_dev/ 2>&1 | tr '\n' ' ')"; exit $rc
