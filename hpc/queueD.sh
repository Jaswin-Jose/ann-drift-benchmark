#!/bin/bash
# Churn-based dirtiness variant of the local policy on MS-Turing; uses the threads freed by the HNSW job before it.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
while kill -0 $(cat logs/hnsw.pid) 2>/dev/null; do sleep 15; done
R="hpc/run.sh 12 src/v2/run_stream.py"
$R --nlist 1024 --nq 2000 --tag churn --methods "locallloyd:churn=1" > logs/D_ms1024.log 2>&1
$R --dataset sift_clu --nlist 1024 --L 500000 --step 25000 --tag churn --methods "locallloyd:churn=1" > logs/D_sift.log 2>&1
$R --nlist 1024 --nq 2000 --tag churn --methods "locallloyd:churn=1+delta=0.05" > logs/D_ms1024b.log 2>&1
echo DONE > logs/queueD.done
