#!/bin/bash
# Stages 0 and 1: held-out query streams, then probing profiles.
# usage: v3_stage1.sh {sift|gist|msturing} THREADS   (one chain per dataset family; keep the total thread count within the machine)
# Writes logs/v3_stage1_<family>.done or .failed.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
F=$1; T=${2:-16}
fail() { echo "FAILED $1" > logs/v3_stage1_$F.failed; exit 1; }
rm -f logs/v3_stage1_$F.done logs/v3_stage1_$F.failed
if [ "$F" = msturing ]; then
  [ -f data_v2/msturingh_holdpos.npy ] || hpc/run.sh $T src/v3/make_holdout.py --dataset msturing --frac 0.003 > logs/v3_hold_msturing.log 2>&1 || fail hold
  hpc/run.sh $T src/v3/profiles.py --dataset msturingh --nlist 4096 --L 5000000 --step 250000 > logs/v3_prof_msturingh.log 2>&1 || fail prof
else
  for o in clu rnd; do
    [ -f data_v2/${F}_${o}h_holdpos.npy ] || hpc/run.sh $T src/v3/make_holdout.py --dataset ${F}_$o --frac 0.03 > logs/v3_hold_${F}_$o.log 2>&1 || fail hold_$o
  done
  hpc/run.sh $T src/v3/profiles.py --dataset ${F}_cluh > logs/v3_prof_${F}_cluh.log 2>&1 || fail clu
  hpc/run.sh $T src/v3/profiles.py --dataset ${F}_rndh --policies static > logs/v3_prof_${F}_rndh.log 2>&1 || fail rnd
fi
date > logs/v3_stage1_$F.done
