#!/bin/bash
#SBATCH --job-name=wsp-f4-contexts
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:45:00
#SBATCH --array=0-4

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
folder=enhancements/gpu_campaign
export PYTHONPATH="$PWD:$PWD/$folder/transport_v5:$PWD/$folder/transport_v2:$PWD/$folder"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c final_frozen_followup_inputs.sha256 --status
sha256sum -c final_frozen_runner_v5.sha256 --status
sha256sum -c f4_inputs.sha256 --status
banks=(60101 60103 60107 60109 60113)
bank=${banks[$SLURM_ARRAY_TASK_ID]}
sha256sum -c "runs/3714404/$bank.sha256" --status
out="runs/$SLURM_ARRAY_JOB_ID"
mkdir -p -- "$out" || { sleep 1; test -d "$out"; }
srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
  "$folder/transport_final/cpu_f4_contexts.py" "$bank" runs/3714404 "runs/3714442/$bank.json" "$out/$bank.json"
sha256sum "$out/$bank.json" > "$out/$bank.sha256"
