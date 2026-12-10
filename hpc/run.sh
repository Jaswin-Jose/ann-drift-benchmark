#!/bin/bash
# usage: run.sh THREADS script.py args...   (pins every thread pool; shared-HPC etiquette)
T=$1; shift
export V2_THREADS=$T OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T V2_DATA=data_v2
exec ${PYTHON:-~/r4/.venv/bin/python} "$@"
