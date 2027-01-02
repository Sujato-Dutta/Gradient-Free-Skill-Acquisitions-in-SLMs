#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc cuda python3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/enhancements/communication_extension:$PWD/enhancements/gpu_campaign"
runtime="${WSP_VISTA_PYTHON:-$PWD/runtime/bin/python}"
code=enhancements/final_review
runner=("$runtime" -u "$code/run_vista.py")
phase="$1"
output="records/original-followup"
mkdir -p -- "$output"

if [[ "$phase" == vlm ]]; then
  pinned="$WORK/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
  "${runner[@]}" "$code/vlm_distributed.py" "$pinned" assets/vision/mnist "$output/vlm-distributed-${SLURM_JOB_ID}.json"
  exit
fi

original="${WSP_ORIGINAL_DIR:?Set WSP_ORIGINAL_DIR to the staged original archive}"
panel=enhancements/gpu_campaign/placement_inputs.pt
banks=(60101 60103 60107 60109 60113)
bank="${banks[${SLURM_ARRAY_TASK_ID:-0}]}"
prefix="$output/$bank"
inputs=("$bank" "$original/bundles" "$panel")
port=()
domain="${WSP_FOLLOWUP_DOMAIN:-optdigits}"
if [[ "$domain" == mnist ]]; then
  port_dir="${WSP_ORIGINAL_PORT_DIR:-$original/ports}"
  test -s "$port_dir/$bank.pt"
  port=(--sidecar "$port_dir/$bank.pt")
elif [[ "$domain" != optdigits ]]; then
  printf 'Unknown dataset %s\n' "$domain" >&2
  exit 2
fi
case "$phase" in
  replay)
    "${runner[@]}" "$code/original_replay.py" "${inputs[@]}" "$prefix-replay-${SLURM_JOB_ID}.json" "${port[@]}"
    ;;
  probe|match)
    seed="$2"
    qv=()
    if [[ "$seed" != analytical ]]; then
      candidate="$original/qv/$bank-$seed"
      qv=(--checkpoint "$candidate.pt" --checkpoint-receipt "$candidate.json")
    fi
    if [[ "$phase" == probe ]]; then
      device=()
      if [[ ${WSP_PROBE_CUDA:-0} == 1 ]]; then
        device=(--cuda)
      fi
      "${runner[@]}" "$code/original_followup.py" probe "${inputs[@]}" \
        "$prefix-$seed-$domain-probe-${SLURM_JOB_ID}.json" --domain "$domain" "${qv[@]}" "${port[@]}" "${device[@]}"
    else
      selection="$prefix-$seed-gain-${SLURM_JOB_ID}.json"
      "${runner[@]}" "$code/original_followup.py" select "${inputs[@]}" "$selection" "${qv[@]}" "${port[@]}"
      "${runner[@]}" "$code/original_followup.py" score "${inputs[@]}" \
        "$prefix-$seed-$domain-matched-${SLURM_JOB_ID}.json" --domain "$domain" \
        --selection "$selection" "${qv[@]}" "${port[@]}"
    fi
    ;;
  *) printf 'Unknown stage %s\n' "$phase" >&2; exit 2 ;;
esac
