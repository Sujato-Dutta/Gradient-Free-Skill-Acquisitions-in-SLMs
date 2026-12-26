#!/bin/bash
#SBATCH --job-name=wsp-frozen-summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "$SLURM_SUBMIT_DIR"
folder=enhancements/gpu_campaign
export PYTHONPATH="$PWD:$PWD/$folder" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c final_frozen_followup_inputs.sha256 --status
sha256sum -c final_frozen_context_inputs.sha256 --status
sha256sum -c final_frozen_paired_inputs.sha256 --status
d2="runs/${1:?D2 job required}"
contexts="runs/${2:?Context job required}"
cf="runs/${3:?CF job required}"
out="runs/$SLURM_JOB_ID"
mkdir -- "$out"
summary=(srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u "$folder/summarize_frozen_followup.py")
"${summary[@]}" D2 "$d2" "$out/F1.json"
"${summary[@]}" contexts "$contexts" "$out/F2.json"
"${summary[@]}" CF "$cf" "$out/F3.json" --reference "$d2"
sha256sum "$out/"*.json "$d2/"*.json "$contexts/"*.json "$cf/"*.json > "$out/records.sha256"
tar -czf "../frozen-followup-results-$SLURM_JOB_ID.tar.gz" "$out" "$d2" "$contexts" "$cf"
sha256sum "../frozen-followup-results-$SLURM_JOB_ID.tar.gz"
