#!/bin/bash
#SBATCH --job-name=cs785-eval --account=account --partition=general --qos=standard
#SBATCH --cpus-per-task=2 --mem=48G --time=01:00:00
#SBATCH --output=/path/to/workspace/dh2/slurm/p2_rescore_%j.out
cd /path/to/workspace/dh2; source /path/to/env
python3 -u scripts/ctx_checks/p2_rescore.py
