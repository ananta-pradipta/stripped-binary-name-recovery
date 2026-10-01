#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=general --qos=standard
#SBATCH --cpus-per-task=2 --mem=48G --time=01:00:00
#SBATCH --output=/project/hz79/_shared/cs785/dh2/slurm/p2_rescore_%j.out
cd /project/hz79/_shared/cs785/dh2; source /home/adp232/phd-research-gpu-env/bin/activate
python3 -u scripts/ctx_checks/p2_rescore.py
