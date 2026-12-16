#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 WSP_ARR_PORTABLE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
hosts=(pythia gptbert tinystories babyllama)
inits=(random analytical)
seeds=(48241 48253 48259)
host="${hosts[$(( SLURM_ARRAY_TASK_ID / 6 ))]}"
init="${inits[$(( (SLURM_ARRAY_TASK_ID / 3) % 2 ))]}"
seed="${seeds[$(( SLURM_ARRAY_TASK_ID % 3 ))]}"
cd portable_probe
(
    flock -x 9
    if [ ! -e enhancements/long_gradient.py ]; then
        cp ../enh_enhancements_long_gradient.py enhancements/long_gradient.py
    fi
    cmp ../enh_enhancements_long_gradient.py enhancements/long_gradient.py
) 9>enhancements/staging.lock
export PYTHONPATH="$PWD"
srun --cpu-bind=threads -n1 -c2 ../arr_env_312/bin/python -u enhancements/long_gradient.py "$host" "$init" "$seed"
