#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
nohup hpc/run.sh 12 src/v2/hnsw_stream.py --M 32 > logs/hnsw_M32.log 2>&1 < /dev/null &
echo $! > logs/hnsw.pid
