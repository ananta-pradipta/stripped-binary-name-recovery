#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=gpu --qos=standard
#SBATCH --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=04:00:00
#SBATCH --output=/project/hz79/_shared/cs785/dh2/slurm/stage0_knockout_%j.out
cd /project/hz79/_shared/cs785/dh2
module load CUDA/12.6.0 2>/dev/null || true
source /home/adp232/phd-research-gpu-env/bin/activate
export HF_HOME=/project/hz79/_shared/cs785/baselines/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
test -s results/stageA/a4_ctx_strings_dm/val.jsonl || { echo "FATAL: stageA digests missing (run stageA_build first)"; exit 1; }
python3 -u scripts/stageA/stage0_knockout.py 2>&1 | grep --line-buffered -av "it/s"; rc=${PIPESTATUS[0]}
echo "EFFECT: stage0 rc=$rc"; exit $rc
