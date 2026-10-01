#!/bin/bash
#SBATCH --job-name=cs785-eval
#SBATCH --output=/project/hz79/_shared/cs785/dh2/slurm/ccs_train_%j.out
# usage: sbatch <partition flags> --export=ALL,VAR=T0_cg,SEED=42,BS=4,ACC=8 ccs_train.sbatch   (course slices: BS=2,ACC=16)
cd /project/hz79/_shared/cs785/dh2
module load CUDA/12.6.0 2>/dev/null || true
source /home/adp232/phd-research-gpu-env/bin/activate
export HF_HOME=/project/hz79/_shared/cs785/baselines/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${VAR:?}" "${SEED:?}"; BS=${BS:-4}; ACC=${ACC:-8}; PRED=${PRED:-1}
TAG=ccs_${VAR}_s${SEED}; MODEL=/project/hz79/_shared/cs785/baselines/hf_local/codet5p-220m; D=results/ccs_ext/$VAR
test -s $D/train.jsonl -a -s $D/val.jsonl -a -s $D/id.jsonl -a -s $D/test.jsonl || { echo "FATAL: $D incomplete"; exit 1; }
echo "EFFECT: start $TAG train $(wc -l < $D/train.jsonl) val $(wc -l < $D/val.jsonl) id $(wc -l < $D/id.jsonl) test $(wc -l < $D/test.jsonl) bs $BS x $ACC host $(hostname)"
if [ ! -f results/a4_$TAG/.train_done ]; then
  python3 -u scripts/a4_train_codet5p.py --tag $TAG --model $MODEL --data-dir $D --bf16 --bs $BS --accum $ACC --max-src 1280 --epochs 3 --eval-every 2000 --seed $SEED 2>&1 | grep --line-buffered -av "it/s"
  rc=${PIPESTATUS[0]}; echo "EFFECT: train rc=$rc"; test $rc -eq 0 || exit $rc; mkdir -p results/a4_$TAG && touch results/a4_$TAG/.train_done
fi
[ "$PRED" = "1" ] || exit 0
python3 -u scripts/a4_predict.py checkpoints/a4_$TAG/best --tag ${TAG}_eval --tiers --rows $D/id.jsonl $D/test.jsonl --max-src 1280 --bf16 --bs ${PBS:-32} 2>&1 | grep --line-buffered -av "it/s"
rc=${PIPESTATUS[0]}; echo "EFFECT: predict rc=$rc $(ls results/a4_${TAG}_eval/ 2>&1 | tr '\n' ' ')"; exit $rc
