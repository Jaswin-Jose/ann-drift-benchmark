#!/bin/bash
# GIST runs, started once the first GIST chain has finished.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
while [ ! -f logs/chain2.done ]; do sleep 15; done
S="--L 500000 --step 25000"
R="hpc/run.sh 12 src/v2/run_stream.py"
$R --dataset gist_clu --nlist 1024 $S --tag mainb --methods locallloyd,ll_norelocate > logs/B_gist_clu.log 2>&1
$R --dataset gist_rnd --nlist 1024 $S --tag mainb --methods locallloyd > logs/B_gist_rnd.log 2>&1
for seed in 1 2; do
$R --dataset gist_clu --nlist 1024 $S --tag main --seed $seed --methods static,recluster,lloyd1,relocate,locallloyd > logs/B_seed${seed}_gist.log 2>&1
done
$R --dataset gist_clu --nlist 1024 $S --tag frontier --methods "recluster:every=4,lloyd:every=4" > logs/B_frontier_gist.log 2>&1
echo DONE > logs/queueB.done
