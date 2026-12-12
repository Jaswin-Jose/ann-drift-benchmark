#!/bin/bash
# Extra clustering seeds for one stream (static + recluster, alpha 0.1), run one after another.
# usage: v3_seeds.sh DATASET NLIST THREADS "SEEDS" [extra profiles.py args]
# Writes logs/v3_seeds_<dataset>.done or .failed. Skips a seed whose result JSON exists.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
D=$1; K=$2; T=$3; SEEDS=$4; shift 4
rm -f logs/v3_seeds_$D.done logs/v3_seeds_$D.failed
for s in $SEEDS; do
  [ -f results/v3/${D}_nl${K}_seed$s.json ] && continue
  hpc/run.sh $T src/v3/profiles.py --dataset $D --nlist $K --seed $s --policies static,recluster "$@" \
    > logs/v3_prof_${D}_seed$s.log 2>&1 || { echo "prof seed $s" > logs/v3_seeds_$D.failed; exit 1; }
  hpc/run.sh 4 src/v3/calib.py --dataset $D --nlist $K --seed $s --alphas 0.1 \
    > logs/v3_calib_${D}_seed$s.log 2>&1 || { echo "calib seed $s" > logs/v3_seeds_$D.failed; exit 1; }
done
date > logs/v3_seeds_$D.done
