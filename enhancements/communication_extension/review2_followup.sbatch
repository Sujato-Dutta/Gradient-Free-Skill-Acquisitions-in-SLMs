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
bank=$2

run_new() {
  local output=$1
  shift
  if [[ ! -f "$output" ]]; then
    "${runner[@]}" "$@" "$output"
  fi
}

case "$1" in
  e7-fit)
    method=$3
    seed=$4
    run_new "$out/e7_${bank}_${method}_${seed}.json" "$campaign/e7_selective.py" "$bank" "$method" "$seed" "$panel"
    ;;
  e7-controls)
    run_new "$out/e7_${bank}_analytical_V_62721.json" "$campaign/e7_selective.py" "$bank" analytical_V 62721 "$panel"
    for seed in 62721 62722 62723; do
      run_new "$out/e7_${bank}_adamw_existing_V_${seed}.json" "$campaign/e7_selective.py" "$bank" adamw_existing_V "$seed" "$panel"
    done
    ;;
  e5-extra)
    domain=$3
    for arm in placement stock D2 CF rank_one; do
      run_new "$out/e5extra_${bank}_${domain}_${arm}.json" "$campaign/e5_supplement.py" "$bank" "$domain" "$arm" "$panel"
    done
    ;;
  e8)
    domain=$3
    for arm in D2 CF; do
      run_new "$out/e8_${bank}_${domain}_${arm}.json" "$campaign/e8_causal.py" "$bank" "$domain" "$arm" "$panel" ../../runs/3714404
    done
    ;;
  *)
    echo "Unknown follow-up stage: $1" >&2
    exit 2
    ;;
esac
