#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 WSP_ARR_PORTABLE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
cd portable_probe
install -m 600 ../enh_terminal_runner.py enhancements/terminal_runner.py
install -m 600 ../enh_terminal_capacity_rule.json enhancements/terminal_capacity_rule.json
export PYTHONPATH="$PWD"
srun --cpu-bind=threads -n1 -c2 ../arr_env_312/bin/python -u enhancements/terminal_runner.py tinystories --terminal
