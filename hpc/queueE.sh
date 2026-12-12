#!/bin/bash
# MS-Turing: sensitivity of the local policy to its neighbourhood width and split threshold.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
hpc/run.sh 12 src/v2/run_stream.py --nlist 1024 --nq 2000 --tag sens --methods "locallloyd:r=64,locallloyd:hi=1.5,locallloyd:r=64+ring=16+hi=1.5,locallloyd:r=4" > logs/E_ms1024.log 2>&1
echo DONE > logs/queueE.done
