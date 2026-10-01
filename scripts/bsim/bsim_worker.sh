#!/bin/bash
# $1 = binary id. Dump BSim vectors (medium_nosize) for every function of one stripped_v2 ELF.
SG=/path/to/workspace/dh2/symgen_v2; BS=/path/to/workspace/dh2/bsim
TOOLS=/path/to/workspace/tools; JH=$TOOLS/jdk-21.0.12+8
STRIP=/path/to/workspace/relift_ws/data/stripped_v2/$1
OUT=$BS/vecs/$1.tsv
[ -s "$OUT" ] && grep -q . "$OUT" && [ -f "$BS/vecs/$1.done" ] && exit 0
[ -f "$STRIP" ] || { echo "$1 MISSING_STRIPPED"; exit 0; }
BASE=$(cat $SG/bases/$1 2>/dev/null || echo 0x0)
GP=${TMPDIR:-/tmp}/user_bs_$1; DBL=${TMPDIR:-/tmp}/user_bsdb_$1
for attempt in 1 2; do
  rm -rf "$GP" "$DBL"; mkdir -p "$GP" "$DBL"; cp $BS/db/bsim_nosize.mv.db $DBL/
  JAVA_HOME=$JH PATH=$JH/bin:$PATH timeout 3600 $TOOLS/ghidra_11.2.1_PUBLIC/support/analyzeHeadless \
    "$GP" p -import "$STRIP" -scriptPath $BS/scripts -postScript DumpBsimVectors.java $DBL/bsim_nosize.mv.db "$OUT" "$BASE" \
    -deleteProject -max-cpu 2 > $BS/logs/$1.log 2>&1
  if grep -q BSIM_DUMP_DONE $BS/logs/$1.log; then touch $BS/vecs/$1.done; grep -h BSIM_DUMP_DONE $BS/logs/$1.log | sed "s/^/$1 attempt=$attempt /"; break; fi
  echo "$1 attempt=$attempt FAILED"
done
rm -rf "$GP" "$DBL"
