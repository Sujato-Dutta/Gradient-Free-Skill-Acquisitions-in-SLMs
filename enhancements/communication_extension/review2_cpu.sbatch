#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
campaign=enhancements/communication_extension
previous=$(cd ../.. && pwd -P)/runs
export PYTHONPATH="$PWD:$PWD/$campaign:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
mkdir -p -- "$campaign/records"
banks=(60101 60103 60107 60109 60113)
runner=(srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u)
case "$1" in
  e3)
    sha256sum -c "$campaign/e3_retry.sha256" --status
    for ((idx=SLURM_ARRAY_TASK_ID; idx<${#banks[@]}; idx+=3)); do
      bank=${banks[idx]}
      dest="$campaign/records/e3_${bank}.json"
      if [[ ! -f "$dest" ]]; then
        "${runner[@]}" "$campaign/e3_accessibility_retry.py" "$bank" enhancements/gpu_campaign/placement_inputs.pt "$dest"
      fi
    done
    ;;
  e6)
    sha256sum -c "$campaign/e6_runner.sha256" --status
    for ((idx=SLURM_ARRAY_TASK_ID; idx<${#banks[@]}; idx+=2)); do
      bank=${banks[idx]}
      "${runner[@]}" "$campaign/e6_gain.py" "$bank" "$previous/3714442/$bank.json" "$previous/3714738/$bank.json" \
        "$campaign/records/e6" --bundles "$previous/3714404"
    done
    ;;
  *)
    echo "Unknown second-review stage: $1" >&2
    exit 2
    ;;
esac
