#!/bin/bash
#SBATCH --job-name=cs785-eval --account=account --partition=general --qos=standard
#SBATCH --cpus-per-task=2 --mem=32G --time=02:00:00
#SBATCH --output=/path/to/workspace/dh2/slurm/samefile_analyze_%j.out
cd /path/to/workspace/dh2
source /path/to/env
python3 -u scripts/ctx_checks/samefile_analyze.py; rc=$?; echo "EFFECT: samefile_analyze rc=$rc"; exit $rc
