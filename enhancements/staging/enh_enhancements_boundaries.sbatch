#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 WSP_ARR_PORTABLE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
hosts=(pythia gptbert tinystories babyllama)
host="${hosts[$SLURM_ARRAY_TASK_ID]}"
cd portable_probe
(
    flock -x 9
    for file in capacity_boundaries.py capacity_amendment.json; do
        if [ ! -e "enhancements/$file" ]; then
            cp "../enh_enhancements_$file" "enhancements/$file"
        fi
        cmp "../enh_enhancements_$file" "enhancements/$file"
    done
) 9>enhancements/staging.lock
export PYTHONPATH="$PWD"
srun --cpu-bind=threads -n1 -c2 ../arr_env_312/bin/python -u enhancements/capacity_boundaries.py "$host"
