#!/bin/bash
#SBATCH --job-name=wsp-transport-decision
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
sha256sum -c class_transport_v2_inputs.sha256
sha256sum -c transport_followup_inputs.sha256
out="runs/$SLURM_JOB_ID"
mkdir -- "$out"
for wave in "$@"; do
  for row in runs/"$wave"/*.json; do
    target="$out/${row##*/}"
    test ! -e "$target"
    cp -- "$row" "$target"
  done
done
srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
  enhancements/gpu_campaign/summarize_class_transport.py "$out"
sha256sum "$out/"*.json > "$out/records.sha256"
