#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
campaign=enhancements/communication_extension
analysis="$campaign/review2_analysis_code"
output="$campaign/records"
panel=enhancements/gpu_campaign/placement_inputs.pt
export PYTHONPATH="$PWD:$PWD/$campaign:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
sha256sum -c "$campaign/review2_analysis.sha256" --status

domains=(optdigits mnist)
domain=${domains[SLURM_ARRAY_TASK_ID]}
scales=(0 0.25 0.5 0.6666666666666666 1 1.3333333333333333 2)
record="$output/e5extra_60101_$domain"

score() {
  local target=$1 arm=$2
  shift 2
  if [[ ! -s "$target" ]]; then
    local tmp="$output/.${target##*/}.$SLURM_JOB_ID.$SLURM_ARRAY_TASK_ID"
    srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
      "$analysis/e5_reference_ready.py" 60101 "$domain" "$arm" "$panel" "$tmp" "$@"
    test -s "$tmp"
    mv -n -- "$tmp" "$target"
  fi
  sha256sum "$target"
}

for index in 1 2 3 4 5 6; do
  if [[ "$domain" == optdigits && "$index" == 4 ]]; then
    continue
  fi
  score "${record}_CF_scale_$index.json" CF --gain "${scales[index]}"
done
for seed in 62721 62722 62723; do
  score "${record}_adamw_existing_V_$seed.json" selective \
    --selective "$output/e7_60101_adamw_existing_V_$seed.pt"
done
