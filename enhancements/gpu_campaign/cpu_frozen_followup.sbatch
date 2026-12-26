#!/bin/bash
#SBATCH --job-name=wsp-frozen-followup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --array=0-4

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "$SLURM_SUBMIT_DIR"
folder=enhancements/gpu_campaign
export PYTHONPATH="$PWD:$PWD/$folder/transport_v2:$PWD/$folder" PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c final_frozen_followup_inputs.sha256 --status
banks=(60101 60103 60107 60109 60113)
bank=${banks[$SLURM_ARRAY_TASK_ID]}
out="runs/${WSP_JOB_OUTPUT:-$SLURM_ARRAY_JOB_ID}"
mkdir -p -- "$out" || { sleep 1; test -d "$out"; }
launch=(srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u)
case "${1:?Mode required}" in
  prepare)
    "${launch[@]}" "$folder/transport_v4/cpu_frozen_followup.py" prepare "$bank" "$out/$bank.pt"
    sha256sum "$out/$bank.pt" > "$out/$bank.sha256"
    ;;
  D2|CF)
    fit="runs/${2:?Frozen inputs job required}"
    for source in "${banks[@]}"; do sha256sum -c "$fit/$source.sha256" --status; done
    "${launch[@]}" "$folder/transport_v4/cpu_frozen_followup.py" swap "$bank" "$1" "$fit" "$out/$bank.json"
    if [[ "$1" == CF ]]; then
      sha256sum -c final_frozen_paired_inputs.sha256 --status
      "${launch[@]}" "$folder/transport_v4/cpu_frozen_paired_retention.py" "$bank" "$fit" "$out/$bank-retention.json"
    fi
    ;;
  contexts)
    fit="runs/${2:?Frozen inputs job required}"
    sha256sum -c "$fit/$bank.sha256" --status
    sha256sum -c final_frozen_context_inputs.sha256 --status
    "${launch[@]}" "$folder/transport_v4/cpu_frozen_contexts.py" "$bank" "$fit" "$out/$bank.json"
    ;;
  *) exit 2 ;;
esac
