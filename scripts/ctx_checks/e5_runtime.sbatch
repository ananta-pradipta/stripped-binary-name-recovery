#!/bin/bash
#SBATCH --job-name=cs785-eval --account=hz79 --partition=gpu --qos=standard
#SBATCH --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=03:00:00
#SBATCH --output=/project/hz79/_shared/cs785/dh2/slurm/e5_runtime_%j.out
cd /project/hz79/_shared/cs785/dh2
module load CUDA/12.6.0 2>/dev/null || true
source /home/adp232/phd-research-gpu-env/bin/activate
export HF_HOME=/project/hz79/_shared/cs785/baselines/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
TOOLS=/project/hz79/_shared/cs785/tools; JH=$TOOLS/jdk-21.0.12+8; SG=$PWD/symgen_v2
for B in cvs_cvs_O0 lighttpd_lighttpd_O2 nginx118_nginx118_O2; do
  OUT=$TMPDIR/e5_$B.json; GP=$TMPDIR/e5gp_$B; rm -rf $GP; mkdir -p $GP
  BASE=$(cat $SG/bases/$B 2>/dev/null || echo 0x0)
  S=$(date +%s.%N)
  JAVA_HOME=$JH PATH=$JH/bin:$PATH timeout 2400 $TOOLS/ghidra_11.2.1_PUBLIC/support/analyzeHeadless "$GP" p -import /project/hz79/_shared/cs785/relift_ws/data/stripped_v2/$B -scriptPath $SG \
    -postScript GhidraExportDecompMasked.py $SG/addrs/$B.addrs "$OUT" "$BASE" -deleteProject -max-cpu 2 > $TMPDIR/e5_$B.log 2>&1
  E=$(date +%s.%N); G=$(python3 -c "print($E-$S)")
  echo "EFFECT: ghidra $B ${G}s $(grep -h EXPORT_DONE $TMPDIR/e5_$B.log)"
  BIN=$B DECOMP_JSON=$OUT GHIDRA_SEC=$G python3 -u scripts/ctx_checks/e5_runtime.py 2>&1 | grep -v Warning
done
