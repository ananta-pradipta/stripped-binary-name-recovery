#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=general --qos=standard
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=120G --time=24:00:00 --array=0-7
#SBATCH --output=/project/hz79/_shared/cs785/dh2/bsim/logs/array_%A_%a.out
BS=/project/hz79/_shared/cs785/dh2/bsim; cd $BS
xargs -a shard_0${SLURM_ARRAY_TASK_ID} -P 15 -I{} bash scripts/bsim_worker.sh {}
echo "EFFECT: shard ${SLURM_ARRAY_TASK_ID} done=$(ls vecs/*.done | wc -l)"
