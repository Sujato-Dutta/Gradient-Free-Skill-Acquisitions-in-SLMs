#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
root=enhancements/communication_extension
code="$root/review3_pairing"
records="$root/records"
export PYTHONPATH="$PWD:$PWD/$root:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c "$code/sha256.txt" --status
flags=()
result="$records/e7_e8_bank_panel.json"
if [[ ${1:-} == anchor ]]; then
  flags=(--anchor)
  result="$records/e7_anchor_fixed_gain.json"
fi
if [[ ! -e "$result" ]]; then
  srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u \
    "$code/e7_e8_bank_panel.py" "$records" "$result" "${flags[@]}"
fi
sha256sum "$result"
