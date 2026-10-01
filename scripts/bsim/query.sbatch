#!/bin/bash
#SBATCH --job-name=cs785-eval --account=account --partition=general --qos=standard
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=160G --time=12:00:00
#SBATCH --output=/path/to/workspace/dh2/bsim/logs/query_%j.out
source /path/to/env
python3 -u scripts/bsim_query.py
