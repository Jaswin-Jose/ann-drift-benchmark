#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
ME=static,recluster,refresh,lloyd1,splitmerge,dedrift,relocate,recluster4
for ds in sift_clu sift_rnd gist_clu gist_rnd; do
hpc/run.sh 12 src/v2/run_stream.py --dataset $ds --nlist 1024 --L 500000 --step 25000 --tag main --methods $ME > logs/main_$ds.log 2>&1
done
echo DONE > logs/chain2.done
