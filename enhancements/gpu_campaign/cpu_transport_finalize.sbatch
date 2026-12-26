#!/bin/bash
#SBATCH --job-name=wsp-confirm-summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:05:00

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD:$PWD/enhancements/gpu_campaign" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c transport_followup_inputs.sha256
source="runs/${1:?Supply the five-bank confirmation job ID}"
decision="${2:?Supply the E2 decision receipt}"
out="runs/$SLURM_JOB_ID"
mkdir -- "$out"
for bank in 60101 60103 60107 60109 60113; do
  cp -- "$source/$bank.json" "$out/"
  if [[ -f "$source/$bank.pt" ]]; then
    cp -- "$source/$bank.pt" "$out/"
  fi
done
srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
  enhancements/gpu_campaign/summarize_transport_followup.py confirmation "$out" "$decision"
find "$out" -maxdepth 1 -type f ! -name records.sha256 -print0 | sort -z | xargs -0 sha256sum > "$out/records.sha256"
tar -czf "../confirm-transport-results-$SLURM_JOB_ID.tar.gz" "$out"
sha256sum "../confirm-transport-results-$SLURM_JOB_ID.tar.gz"
