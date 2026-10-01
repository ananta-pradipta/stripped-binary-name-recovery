#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=general --qos=standard
#SBATCH --cpus-per-task=4 --mem=96G --time=10:00:00
#SBATCH --output=/project/hz79/_shared/cs785/dh2/slurm/neardup_%j.out
cd /project/hz79/_shared/cs785/dh2
source /home/adp232/phd-research-gpu-env/bin/activate
export PYTHONHASHSEED=0
python3 -u scripts/ctx_checks/neardup_audit.py; echo "EFFECT: rc=$?"
