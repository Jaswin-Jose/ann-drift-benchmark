#!/bin/bash
# MS-Turing nlist-4096 work, after the first MS-Turing chain has released its threads
cd ~/r4v2
R="./run.sh 12 src/v2/run_stream.py"
$R --nlist 4096 --nq 2000 --tag q2kb --dump-states 20 --methods static,locallloyd,recluster:every=20 > logs/C_ms4096.log 2>&1
./run.sh 4 src/v2/walltime.py --dataset msturing --nlist 4096 --state 20 --methods "static,recluster:every=20,locallloyd" > logs/C_wall_ms.log 2>&1
$R --nlist 1024 --nq 2000 --tag frontier --methods "recluster:every=4,recluster:every=10,lloyd:every=4,lloyd:every=10" > logs/C_frontier_ms.log 2>&1
echo DONE > logs/queueC.done
