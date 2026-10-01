#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=general --qos=standard
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=03:00:00
#SBATCH --output=/project/hz79/_shared/cs785/dh2/bsim/logs/evidence_%j.out
source /home/adp232/phd-research-gpu-env/bin/activate
python3 -u scripts/input_evidence.py
