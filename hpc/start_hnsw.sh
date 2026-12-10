#!/bin/bash
cd ~/r4v2
nohup ./run.sh 12 src/v2/hnsw_stream.py --M 32 > logs/hnsw_M32.log 2>&1 < /dev/null &
echo $! > logs/hnsw.pid
