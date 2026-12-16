#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 WSP_ARR_PORTABLE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
cd portable_probe
if [ ! -e enhancements/bert_diagnose.py ]; then
    cp ../enh_enhancements_bert_diagnose.py enhancements/bert_diagnose.py
fi
cmp ../enh_enhancements_bert_diagnose.py enhancements/bert_diagnose.py
export PYTHONPATH="$PWD"
srun --cpu-bind=threads -n1 -c2 ../arr_env_312/bin/python -u enhancements/bert_diagnose.py
