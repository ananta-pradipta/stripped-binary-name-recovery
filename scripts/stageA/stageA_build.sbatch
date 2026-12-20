#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=general --qos=standard
#SBATCH --cpus-per-task=4 --mem=64G --time=06:00:00
#SBATCH --output=/project/hz79/_shared/cs785/dh2/slurm/stageA_build_%j.out
cd /project/hz79/_shared/cs785/dh2
source /home/adp232/phd-research-gpu-env/bin/activate
python3 -u scripts/stageA/stageA_build.py; rc=$?
echo "EFFECT: stageA_build rc=$rc"; ls results/stageA/f1/*/ 2>/dev/null | head; exit $rc
