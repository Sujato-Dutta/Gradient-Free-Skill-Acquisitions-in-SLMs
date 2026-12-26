#!/bin/bash
#SBATCH --job-name=wsp-transport-checks
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
#SBATCH --array=0-2

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c class_transport_inputs.sha256
out="runs/$SLURM_ARRAY_JOB_ID"
mkdir -p -- "$out"
if [[ $SLURM_ARRAY_TASK_ID == 2 ]]; then
  srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
    enhancements/gpu_campaign/cpu_text_parity.py "$out/text-parity.json"
else
  banks=(60013 60017)
  bank=${banks[$SLURM_ARRAY_TASK_ID]}
  srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
    enhancements/gpu_campaign/cpu_class_transport.py "$bank" replay 0 "$out/tinystories-$bank.json"
fi
