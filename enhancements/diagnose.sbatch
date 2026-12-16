#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 WSP_ARR_PORTABLE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
host=babyllama
if [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then host=tinystories; fi
cd portable_probe
mkdir -p enhancements
(
    flock -x 9
    for file in data.py diagnose.py protocol.json cohorts.json; do
        if [ ! -e "enhancements/$file" ]; then
            cp "../enh_enhancements_$file" "enhancements/$file"
        fi
        cmp "../enh_enhancements_$file" "enhancements/$file"
    done
) 9>enhancements/staging.lock
export PYTHONPATH="$PWD"
srun --cpu-bind=threads -n1 -c2 ../arr_env_312/bin/python -u enhancements/diagnose.py "$host"
