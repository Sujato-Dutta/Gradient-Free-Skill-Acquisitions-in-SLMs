#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root=enhancements/communication_extension/e9
fallback="$root/qwen25_15b_fallback"
data="$fallback/records"
export PYTHONPATH="$PWD:$PWD/enhancements/gpu_campaign:$PWD/enhancements/communication_extension:$PWD/$fallback:$PWD/$root"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c "$root/gate_recovery.sha256"
result="$data/gate_recovery.json"
if [[ ! -e "$result" ]]; then
  srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u "$root/gate_recovery.py" \
    "$fallback/protocol.json" "$data/checkpoint.json" "$data/stage_a.json" "$data/layer_diagnostic.json" \
    "$root/gate_recovery_exclusions.json" enhancements/gpu_campaign/placement_inputs.pt "$result"
fi
sha256sum "$result"
