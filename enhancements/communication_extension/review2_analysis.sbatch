#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
campaign=enhancements/communication_extension
analysis="$campaign/review2_analysis_code"
out="$campaign/records"
panel=enhancements/gpu_campaign/placement_inputs.pt
export PYTHONPATH="$PWD:$PWD/$campaign:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
sha256sum -c "$campaign/review2_analysis.sha256" --status
runner=(srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u)

case "$1" in
  e7)
    scales=(0 0.25 0.5 0.6666666666666666 1 1.3333333333333333 2)
    for domain in optdigits mnist; do
      prefix="$out/e5extra_60101_$domain"
      for index in 1 2 3 4 5 6; do
        if [[ "$domain" == optdigits && "$index" == 4 ]]; then
          continue
        fi
        target="${prefix}_CF_scale_$index.json"
        if [[ ! -f "$target" ]]; then
          "${runner[@]}" "$analysis/e5_reference_ready.py" 60101 "$domain" CF "$panel" "$target" --gain "${scales[index]}"
        fi
      done
      for seed in 62721 62722 62723; do
        target="${prefix}_adamw_existing_V_$seed.json"
        if [[ ! -f "$target" ]]; then
          "${runner[@]}" "$analysis/e5_reference_ready.py" 60101 "$domain" selective "$panel" "$target" --selective "$out/e7_60101_adamw_existing_V_$seed.pt"
        fi
      done
    done
    "${runner[@]}" "$analysis/e7_matched_heldout.py" "$out" "$out/e7_matched_heldout.json"
    sha256sum "$out/e7_matched_heldout.json"
    ;;
  e8-analytic|e8-selective)
    arms=(D2 CF)
    if [[ "$1" == e8-selective ]]; then
      arms=(selective)
    fi
    for arm in "${arms[@]}"; do
      for domain in optdigits mnist; do
        target="$out/e8_summary_${domain}_$arm.json"
        if [[ ! -f "$target" ]]; then
          "${runner[@]}" "$analysis/e8_summary.py" "$out" "$target" --domain "$domain" --arm "$arm"
        fi
        sha256sum "$target"
      done
    done
    ;;
  *)
    echo "Unknown analysis phase: $1" >&2
    exit 2
    ;;
esac
