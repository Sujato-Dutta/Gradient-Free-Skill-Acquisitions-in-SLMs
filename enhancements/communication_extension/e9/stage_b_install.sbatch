#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root=enhancements/communication_extension/e9
fallback="$root/qwen25_15b_fallback"
export PYTHONPATH="$PWD:$PWD/enhancements/communication_extension:$PWD/enhancements/gpu_campaign:$PWD/$fallback"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum -c "$root/stage_b.sha256"
primary="$fallback/records/stage_a.json"
if "$CAMPAIGN_PYTHON" - "$primary" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
verdict = report["passed"] and all(report["checks"].values())
sys.exit(0 if verdict else 10)
PY
then
  banks=(60901 60903 60907)
  bank=${banks[SLURM_ARRAY_TASK_ID]}
  result="$fallback/records/bank_$bank.json"
  if [[ ! -s "$result" ]]; then
    srun --ntasks=1 --cpus-per-task=2 --cpu-bind=threads "$CAMPAIGN_PYTHON" -u "$root/stage_b_install.py" \
      "$bank" "$fallback/protocol.json" "$fallback/records/checkpoint.json" "$fallback/stage_b_plan.json" \
      "$primary" enhancements/gpu_campaign/placement_inputs.pt "$result"
  fi
  sha256sum "$result"
else
  status=$?
  if [[ "$status" != 10 ]]; then exit "$status"; fi
  printf '%s\n' 'Stage B skipped because Stage A missed the frozen gate.'
fi
