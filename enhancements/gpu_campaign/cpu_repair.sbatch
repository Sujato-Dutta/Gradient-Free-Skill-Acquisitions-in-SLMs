#!/bin/bash
#SBATCH --job-name=wsp-cpu-repair
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:30:00
#SBATCH --array=0-3

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c placement_inputs.sha256
sha256sum -c repair_inputs.sha256
host=${1:?Supply the frozen host name}
methods=(d1 d2)
banks=(60013 60017)
method=${methods[$(( SLURM_ARRAY_TASK_ID % 2 ))]}
bank=${banks[$(( SLURM_ARRAY_TASK_ID / 2 ))]}
out="runs/$SLURM_ARRAY_JOB_ID"
mkdir -p -- "$out"
srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
  enhancements/gpu_campaign/cpu_repair.py "$host" "$method" "$bank" "$out/$host-$method-$bank.json"
