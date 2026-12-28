#!/bin/bash
#SBATCH --job-name=wsp-ext-e2access
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=12:00:00
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
campaign=enhancements/communication_extension
export PYTHONPATH="$PWD:$PWD/$campaign:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
sha256sum -c "$campaign/e2_access_stage.sha256" --status
out="$campaign/records"
mkdir -p -- "$out"
panel=enhancements/gpu_campaign/placement_inputs.pt
for bank in 60013 60017; do
  output="$out/e2_access_$bank.json"
  if [[ ! -f "$output" ]]; then
    srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u "$campaign/e2_access.py" "$bank" "$panel" "$output"
  fi
done
sha256sum "$out"/e2_access_*.json > "$out/e2_access_results.sha256"
