#!/bin/bash
#SBATCH --job-name=wsp-class-transport
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:55:00
#SBATCH --array=0-11

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c class_transport_inputs.sha256
banks=(60013 60017)
arms=(identity counterfactual)
alphas=(0 0.5 1)
bank=${banks[$((SLURM_ARRAY_TASK_ID / 6))]}
arm=${arms[$(((SLURM_ARRAY_TASK_ID % 6) / 3))]}
alpha=${alphas[$((SLURM_ARRAY_TASK_ID % 3))]}
out="runs/$SLURM_ARRAY_JOB_ID"
mkdir -p -- "$out"
srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
  enhancements/gpu_campaign/cpu_class_transport.py "$bank" "$arm" "$alpha" "$out/$bank-$arm-$alpha.json"
