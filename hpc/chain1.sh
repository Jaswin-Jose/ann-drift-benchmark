#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
hpc/run.sh 24 src/v2/precompute_gt.py --nq 2000 > logs/gt2000.log 2>&1
ME=static,recluster,refresh,lloyd1,splitmerge,dedrift,relocate,recluster4
hpc/run.sh 12 src/v2/run_stream.py --nlist 1024 --nq 2000 --tag q2k --methods $ME > logs/q2k_nl1024.log 2>&1 &
hpc/run.sh 12 src/v2/run_stream.py --nlist 4096 --nq 2000 --tag q2k --methods $ME > logs/q2k_nl4096.log 2>&1 &
wait
echo DONE > logs/chain1.done
