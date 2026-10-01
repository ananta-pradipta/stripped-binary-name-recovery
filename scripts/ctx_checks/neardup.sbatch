#!/bin/bash
#SBATCH --job-name=cs785-eval --account=account --partition=general --qos=standard
#SBATCH --cpus-per-task=4 --mem=96G --time=10:00:00
#SBATCH --output=/path/to/workspace/dh2/slurm/neardup_%j.out
cd /path/to/workspace/dh2
source /path/to/env
export PYTHONHASHSEED=0
python3 -u scripts/ctx_checks/neardup_audit.py; echo "EFFECT: rc=$?"
