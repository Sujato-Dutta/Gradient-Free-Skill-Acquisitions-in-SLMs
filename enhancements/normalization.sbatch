#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
cd portable_probe
srun --cpu-bind=threads -n1 -c2 ../arr_env_312/bin/python ../enh_enhancements_normalization.py enhancements/normalization_checks.json
