#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 WSP_ARR_PORTABLE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
hosts=(pythia gptbert tinystories babyllama)
method=(slot_controls capacity_sweep detectability)
host="${hosts[$(( SLURM_ARRAY_TASK_ID % 4 ))]}"
phase="${method[$(( SLURM_ARRAY_TASK_ID / 4 ))]}"
cd portable_probe
export PYTHONPATH="$PWD"
srun --cpu-bind=threads -n1 -c2 ../arr_env_312/bin/python -u enhancements/reviewer.py "$phase" "$host"
