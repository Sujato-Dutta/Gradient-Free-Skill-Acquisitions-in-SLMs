#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
campaign=enhancements/communication_extension
export PYTHONPATH="$PWD:$PWD/$campaign:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
mkdir -p -- "$campaign/records"
out="$campaign/records"
panel=enhancements/gpu_campaign/placement_inputs.pt
mode=$1
id=$SLURM_ARRAY_TASK_ID
banks=(60101 60103 60107 60109 60113)
runner=(srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u)

case "$mode" in
  e1)
    hosts=(babyllama tinystories)
    bank=$((60013 + (id % 2) * 4))
    host=${hosts[id / 2]}
    "${runner[@]}" "$campaign/e1_bottleneck.py" "$host" "$bank" "$panel" "$out/e1_${host}_${bank}.json"
    ;;
  e2)
    bank=$((60013 + id * 4))
    "${runner[@]}" "$campaign/e2_multihead.py" "$bank" "$panel" "$out/e2_$bank.json"
    ;;
  e3)
    bank=${banks[id]}
    "${runner[@]}" "$campaign/e3_accessibility.py" "$bank" "$panel" "$out/e3_$bank.json"
    ;;
  e5)
    bank=${banks[id]}
    for domain in optdigits mnist; do
      prefix="$out/e5_${bank}_${domain}"
      for arm in placement original_value counterfactual_value oracle rank_one; do
        target="${prefix}_$arm.json"
        if [[ ! -f "$target" ]]; then
          "${runner[@]}" "$campaign/e5_mixed.py" "$bank" "$panel" "$domain" "$arm" "$target"
        fi
      done
    done
    ;;
  *)
    echo "Unknown stage: $mode" >&2
    exit 2
    ;;
esac
