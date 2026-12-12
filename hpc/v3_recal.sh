#!/bin/bash
# Rerun stage 2 (calib.py) on the existing per-state tables without redoing stage 1.
# usage: v3_recal.sh    Writes logs/v3_recal.done or .failed. Existing JSONs are backed up to results/v3_bak/ first.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
rm -f logs/v3_recal.done logs/v3_recal.failed
mkdir -p results/v3_bak && cp -n results/v3/*.json results/v3_bak/
pids=""
for d in sift_cluh sift_rndh; do
  hpc/run.sh 2 src/v3/hnsw_study.py --dataset $d --stage2-only $([ $d = sift_rndh ] && echo "--policies lazy") > logs/v3_hnsw2_$d.log 2>&1 & pids="$pids $!"
done
for spec in "sift_cluh 1024" "gist_cluh 1024" "msturingh 4096" "sift_rndh 1024" "gist_rndh 1024"; do
  set -- $spec
  hpc/run.sh 4 src/v3/calib.py --dataset $1 --nlist $2 --seed 0 > logs/v3_calib2_$1.log 2>&1 & pids="$pids $!"
done
ok=1; for p in $pids; do wait $p || ok=0; done
[ $ok = 1 ] && date > logs/v3_recal.done || echo failed > logs/v3_recal.failed
