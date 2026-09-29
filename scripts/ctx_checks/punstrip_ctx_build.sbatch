#!/bin/bash
#SBATCH --job-name=cs785-eval --account=account --partition=general --qos=standard
#SBATCH --cpus-per-task=4 --mem=32G --time=03:00:00
#SBATCH --output=/path/to/workspace/punstrip/slurm/ctx_build_%j.out
set -uo pipefail
cd /path/to/workspace/dh2
source /path/to/env
python3 -u scripts/ctx_checks/punstrip_build_ctxvar.py --modes win10,win5,win20,callgraph,random,empty --splits test || { echo "FATAL: punstrip ctx build failed"; exit 1; }
python3 -u scripts/ctx_checks/tu_locality.py --layout /path/to/workspace/punstrip/data_ctx/layout_test.json --root /path/to/workspace/punstrip/rebuild/dbg --out /path/to/workspace/punstrip/data_ctx/tu_locality_test.json || { echo "FATAL: locality failed"; exit 1; }
echo "EFFECT: punstrip ctx build rc=0"
