#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
campaign=enhancements/communication_extension
export PYTHONPATH="$PWD:$PWD/$campaign:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
sha256sum -c "$campaign/pilot_stage.sha256" --status
out="$campaign/records"
mkdir -p -- "$out"
panel=enhancements/gpu_campaign/placement_inputs.pt
runner=(srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u)
bank=60101

case "$1" in
  e7)
    "${runner[@]}" "$campaign/e7_selective.py" "$bank" selective_V 62721 "$panel" "$out/e7_${bank}_selective_V_62721.json"
    ;;
  e5-extra)
    for arm in placement stock D2 CF rank_one; do
      "${runner[@]}" "$campaign/e5_supplement.py" "$bank" optdigits "$arm" "$panel" "$out/e5extra_${bank}_optdigits_${arm}.json"
    done
    ;;
  e8)
    "${runner[@]}" "$campaign/e8_causal.py" "$bank" optdigits CF "$panel" ../../runs/3714404 "$out/e8_${bank}_optdigits_CF.json"
    ;;
  *)
    echo "Unknown second-review pilot: $1" >&2
    exit 2
    ;;
esac
