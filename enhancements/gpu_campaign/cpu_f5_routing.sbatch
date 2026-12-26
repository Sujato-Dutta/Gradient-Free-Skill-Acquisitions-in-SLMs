#!/bin/bash
#SBATCH --job-name=wsp-f5-routing
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:40:00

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
sha256sum -c f5_inputs.sha256 --status
sha256sum -c runs/3714404/60101.sha256 --status
out="runs/$SLURM_JOB_ID"
mkdir -- "$out"
runner="$folder/transport_final/cpu_f5_routing.py"
srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u "$runner" runs/3714404 "$out/60101.json"
sha256sum "$out/"*.json > "$out/records.sha256"
if [[ -f "$out/60101.pt" ]]; then sha256sum "$out/60101.pt" >> "$out/records.sha256"; fi
