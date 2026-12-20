#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=general --qos=standard
#SBATCH --cpus-per-task=4 --mem=96G --time=06:00:00
#SBATCH --output=/project/hz79/_shared/cs785/dh2/slurm/ccs_build_%j.out
cd /project/hz79/_shared/cs785/dh2
source /home/adp232/phd-research-gpu-env/bin/activate
python3 -u scripts/ccs_ext/ccs_build.py; rc=$?
echo "EFFECT: ccs_build rc=$rc"; wc -l results/ccs_ext/T0_cg/*.jsonl results/ccs_ext/T1_cg/*.jsonl; exit $rc
