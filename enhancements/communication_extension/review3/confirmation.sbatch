#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
root=enhancements/communication_extension
code="$root/review3"
records="$root/records"
panel=enhancements/gpu_campaign/placement_inputs.pt
export PYTHONPATH="$PWD:$PWD/$root:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
sha256sum -c "$root/pilot_stage.sha256" --status
sha256sum -c "$code/sha256.txt" --status
runner=(srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u)
banks=(60101 60103 60107 60109 60113)

case "$1" in
  skills)
    bank=${banks[SLURM_ARRAY_TASK_ID]}
    sha256sum -c "$records/e7_selected_donors.sha256" --status
    result="$records/e7_local_retention_$bank.json"
    if [[ ! -e "$result" ]]; then
      "${runner[@]}" "$code/e7_local_retention.py" "$bank" "$panel" "$records/e7_selected_donors/$bank.pt" "$result"
    fi
    sha256sum "$result"
    ;;
  panel)
    result="$records/e7_e8_bank_panel.json"
    if [[ ! -e "$result" ]]; then
      "${runner[@]}" "$code/e7_e8_bank_panel.py" "$records" "$result"
    fi
    sha256sum "$result"
    ;;
  e3)
    bank=${banks[SLURM_ARRAY_TASK_ID]}
    original="$records/e3_$bank.json"
    result="$records/e3_operating_points_$bank.json"
    if [[ ! -e "$result" ]]; then
      "${runner[@]}" "$code/e3_operating_points.py" "$original" --panel "$panel" --output "$result"
    fi
    sha256sum "$result"
    ;;
  *)
    exit 2
    ;;
esac
