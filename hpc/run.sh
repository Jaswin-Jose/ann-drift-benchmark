#!/bin/bash
# usage: hpc/run.sh THREADS script.py args...
# Pins every thread pool to THREADS so that a job on a shared machine uses only the cores it was given.
T=$1; shift
export V2_THREADS=$T OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T V2_DATA=data_v2
exec ${PYTHON:-python3} "$@"
