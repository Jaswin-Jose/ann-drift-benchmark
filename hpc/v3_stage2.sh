#!/bin/bash
# v3 stage 2: calibration replay for one dataset once its profiles exist. usage: v3_stage2.sh DATASET NLIST THREADS
cd ~/r4v2 || exit 1
D=$1; K=$2; T=${3:-4}
rm -f logs/v3_stage2_$D.done logs/v3_stage2_$D.failed
while [ ! -f results/v3_prof/${D}_nl${K}_seed0/meta.json ]; do sleep 120; done
./run.sh $T src/v3/calib.py --dataset $D --nlist $K > logs/v3_calib_$D.log 2>&1 && date > logs/v3_stage2_$D.done || echo FAILED > logs/v3_stage2_$D.failed
