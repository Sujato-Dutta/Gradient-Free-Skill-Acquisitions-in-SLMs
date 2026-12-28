#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
campaign=enhancements/communication_extension
out="$campaign/records"
panel=enhancements/gpu_campaign/placement_inputs.pt
followup="$campaign/review2_followup.sbatch"
selection="$out/e7_selection_60101.json"
donors="$out/e7_selected_donors"
export PYTHONPATH="$PWD:$PWD/$campaign:$PWD/enhancements/gpu_campaign"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c staged.sha256 --status
sha256sum -c "$campaign/pilot_stage.sha256" --status
sha256sum -c "$campaign/e7_e8_selective.sha256" --status
mkdir -p -- "$out"
runner=(srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u)

select_method() {
  "$CAMPAIGN_PYTHON" -c 'import json,sys; v=json.load(open(sys.argv[1], encoding="utf-8")); print(v["chosen_method"])' "$selection"
}

case "$1" in
  select)
    "${runner[@]}" "$campaign/e7_selection.py" "$out" 60101 "$selection"
    sha256sum "$selection" > "$out/e7_selection_60101.sha256"
    ;;
  donors)
    sha256sum -c "$out/e7_selection_60101.sha256" --status
    method=$(select_method)
    case "$method" in selective_V|selective_QV|selective_QKV) ;; *) exit 2 ;; esac
    mkdir -p -- "$donors"
    for bank in 60101 60103 60107 60109 60113; do
      bash "$followup" e7-fit "$bank" "$method" 62721
      source="$out/e7_${bank}_${method}_62721.pt"
      target="$donors/$bank.pt"
      if [[ ! -e "$target" ]]; then
        staging=$(mktemp "$donors/.$bank.XXXXXXXX")
        trap 'rm -f -- "$staging"' EXIT
        cp -- "$source" "$staging"
        mv -n -- "$staging" "$target"
        rm -f -- "$staging"
        trap - EXIT
      fi
      cmp -- "$source" "$target"
    done
    sha256sum "$donors"/*.pt > "$out/e7_selected_donors.sha256"
    ;;
  heldout)
    for domain in optdigits mnist; do
      placement="$out/e5extra_60101_${domain}_placement.json"
      if [[ ! -f "$placement" ]]; then
        "${runner[@]}" "$campaign/e5_supplement.py" 60101 "$domain" placement "$panel" "$placement"
      fi
      for method in selective_V selective_QV selective_QKV; do
        for seed in 62721 62722 62723; do
          target="$out/e5extra_60101_${domain}_${method}_${seed}.json"
          if [[ ! -f "$target" ]]; then
            "${runner[@]}" "$campaign/e5_supplement.py" 60101 "$domain" selective "$panel" "$target" --selective "$out/e7_60101_${method}_${seed}.pt"
          fi
        done
      done
    done
    ;;
  selective-causal)
    sha256sum -c "$out/e7_selected_donors.sha256" --status
    banks=(60101 60103 60107 60109 60113)
    for ((idx=SLURM_ARRAY_TASK_ID; idx<${#banks[@]}; idx+=2)); do
      bank=${banks[idx]}
      for domain in optdigits mnist; do
        target="$out/e8_${bank}_${domain}_selective.json"
        if [[ ! -f "$target" ]]; then
          "${runner[@]}" "$campaign/e8_selective_ready.py" "$bank" "$domain" selective "$panel" ../../runs/3714404 "$target" --selective-folder "$donors" --include-identity
        fi
      done
    done
    ;;
  *)
    echo "Unknown selective phase: $1" >&2
    exit 2
    ;;
esac
