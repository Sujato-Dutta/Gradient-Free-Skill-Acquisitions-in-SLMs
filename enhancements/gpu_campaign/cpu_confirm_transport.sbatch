#!/bin/bash
#SBATCH --job-name=wsp-transport-confirm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --array=0-4

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD:$PWD/enhancements/gpu_campaign" PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c class_transport_v2_inputs.sha256
sha256sum -c transport_followup_inputs.sha256
banks=(60101 60103 60107 60109 60113)
bank=${banks[$SLURM_ARRAY_TASK_ID]}
out="runs/$SLURM_ARRAY_JOB_ID"
mkdir -p -- "$out"
srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
  enhancements/gpu_campaign/transport_v2/cpu_confirm_transport.py evaluate "$bank" "${1:?Supply the complete E2 summary}" \
  enhancements/gpu_campaign/confirmation_story_panel.json "$out/$bank.json"
