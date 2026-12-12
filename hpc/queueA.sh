#!/bin/bash
# SIFT runs and the MS-Turing nlist-1024 run of the local policy (12 threads, one after another).
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
S="--L 500000 --step 25000"
CORE=static,recluster,lloyd1,splitmerge,dedrift,relocate,locallloyd
R="hpc/run.sh 12 src/v2/run_stream.py"
$R --nlist 1024 --nq 2000 --tag q2kb --methods locallloyd,ll_norelocate > logs/A_ms1024.log 2>&1
$R --dataset sift_rnd --nlist 1024 $S --tag mainb --methods locallloyd > logs/A_sift_rnd.log 2>&1
SENS="locallloyd:r=4,locallloyd:r=8,locallloyd:r=32,locallloyd:delta=0.1,locallloyd:delta=0.4,locallloyd:hi=1.5,locallloyd:hi=3.0,locallloyd:ring=0,locallloyd:ring=8,locallloyd:lo=0.25,dedrift:frac=0.2,splitmerge:lo_mult=0.0"
$R --dataset sift_clu --nlist 1024 $S --tag sens --methods $SENS > logs/A_sens_sift.log 2>&1
for seed in 1 2; do
$R --dataset sift_clu --nlist 1024 $S --tag main --seed $seed --methods $CORE > logs/A_seed${seed}_sift.log 2>&1
done
$R --dataset sift_clu --nlist 1024 $S --tag dump --dump-states 20 --methods static,locallloyd,recluster:every=20 > logs/A_dump_sift.log 2>&1
hpc/run.sh 4 src/v2/walltime.py --dataset sift_clu --nlist 1024 --state 20 --L 500000 --step 25000 --nq 0 --methods "static,recluster:every=20,locallloyd" > logs/A_wall_sift.log 2>&1
FR="recluster:every=2,recluster:every=4,recluster:every=10,lloyd:every=2,lloyd:every=4,lloyd:every=10"
$R --dataset sift_clu --nlist 1024 $S --tag frontier --methods $FR > logs/A_frontier_sift.log 2>&1
for nl in 256 4096; do
$R --dataset sift_clu --nlist $nl $S --tag main --methods $CORE > logs/A_nl${nl}_sift.log 2>&1
done
$R --dataset sift_clu --nlist 1024 --L 500000 --step 5000 --tag step5k --methods $CORE > logs/A_step5k.log 2>&1
$R --dataset sift_clu --nlist 1024 --L 500000 --step 100000 --tag step100k --methods $CORE > logs/A_step100k.log 2>&1
echo DONE > logs/queueA.done
