#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 WSP_ARR_PORTABLE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
host=babyllama
if [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then host=tinystories; fi
cd portable_probe
(
    flock -x 9
    if [ ! -e enhancements/heldout_diagnostic.py ]; then
        cp ../enh_enhancements_heldout_diagnostic.py enhancements/heldout_diagnostic.py
    fi
    cmp ../enh_enhancements_heldout_diagnostic.py enhancements/heldout_diagnostic.py
) 9>enhancements/staging.lock
export PYTHONPATH="$PWD"
srun --cpu-bind=threads -n1 -c2 ../arr_env_312/bin/python -u enhancements/heldout_diagnostic.py "$host"
