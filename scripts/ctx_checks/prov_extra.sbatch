#!/bin/bash
#SBATCH --job-name=cs785-eval --account=account --partition=general --qos=standard
#SBATCH --cpus-per-task=2 --mem=48G --time=04:00:00
#SBATCH --output=/path/to/workspace/dh2/slurm/prov_extra_%j.out
cd /path/to/workspace/dh2
source /path/to/env
python3 -u scripts/ctx_checks/provenance_extra.py || { echo "FATAL: provenance_extra failed"; exit 1; }
python3 -u scripts/ctx_checks/provenance_analyze.py | grep -a 'T16\|T17\|EFFECT'; echo "EFFECT: prov_extra rc=0"
