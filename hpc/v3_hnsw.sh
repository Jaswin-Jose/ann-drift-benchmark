#!/bin/bash
# HNSW study for one dataset family: drifting stream (both policies), then the random-order control (lazy).
# usage: v3_hnsw.sh {sift|gist} THREADS [WAIT_FLAG]   (waits for WAIT_FLAG to exist before starting)
# Writes logs/v3_hnsw_<family>.done or .failed.
cd ~/r4v2 || exit 1
F=$1; T=$2; W=$3
rm -f logs/v3_hnsw_$F.done logs/v3_hnsw_$F.failed
if [ -n "$W" ]; then while [ ! -f "$W" ]; do sleep 60; done; fi
./run.sh $T src/v3/hnsw_study.py --dataset ${F}_cluh > logs/v3_hnsw_${F}_cluh.log 2>&1 || { echo clu > logs/v3_hnsw_$F.failed; exit 1; }
./run.sh $T src/v3/hnsw_study.py --dataset ${F}_rndh --policies lazy > logs/v3_hnsw_${F}_rndh.log 2>&1 || { echo rnd > logs/v3_hnsw_$F.failed; exit 1; }
date > logs/v3_hnsw_$F.done
