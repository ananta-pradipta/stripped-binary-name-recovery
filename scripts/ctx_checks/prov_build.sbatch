#!/bin/bash
#SBATCH --job-name=cs785-eval --account=account --partition=general --qos=standard
#SBATCH --cpus-per-task=4 --mem=48G --time=04:00:00
#SBATCH --output=/path/to/workspace/dh2/slurm/prov_build_%j.out
set -uo pipefail
cd /path/to/workspace/dh2
source /path/to/env
python3 -u scripts/ctx_checks/provenance_build.py || { echo "FATAL: provenance build failed"; exit 1; }
for m in su du; do n=$(wc -l < results/a4_ctx_${m}_dm/test.jsonl); echo "EFFECT: rows $m $n"; [ "$n" -gt 50000 ] || { echo "FATAL: $m rows $n"; exit 1; }; done
echo "EFFECT: prov_build rc=0"
