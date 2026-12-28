#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root=enhancements/communication_extension/e9/qwen25_15b_fallback
export PYTHONPATH="$PWD:$PWD/enhancements/communication_extension:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
sha256sum -c "$root/stage_a.sha256"
record="$root/records/stage_a.json"
if [[ ! -e "$record" ]]; then
  srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u "$root/stage_a.py" \
    "$root/protocol.json" "$root/records/checkpoint.json" enhancements/gpu_campaign/placement_inputs.pt "$record"
fi
sha256sum "$record"
