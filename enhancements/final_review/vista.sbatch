#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc cuda python3
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
runtime="${WSP_VISTA_PYTHON:-python3}"
if [[ -z "${WSP_VISTA_PYTHON:-}" && -e "$PWD/runtime/READY" ]]; then
  runtime="$PWD/runtime/bin/python"
fi
phase="$1"
export PYTHONPATH="$PWD:$PWD/enhancements/communication_extension:$PWD/enhancements/gpu_campaign"
shared_site="$SCRATCH/third_eye_research/.venv/lib/python3.11/site-packages"
if [[ "$runtime" == python3 && -d "$shared_site/transformers" ]]; then
  export WSP_VISTA_EXTRA_SITE="$shared_site"
fi
code=enhancements/final_review
runner=("$runtime" -u "$code/run_vista.py")
panel=enhancements/gpu_campaign/placement_inputs.pt
mkdir -p records

case "$phase" in
  vlm)
    checkpoint="$WORK/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
    for shard in model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
      if [[ ! -s "$checkpoint/$shard" ]]; then
        printf 'Missing pinned checkpoint shard %s/%s\n' "$checkpoint" "$shard" >&2
        exit 2
      fi
    done
    "${runner[@]}" "$code/vlm_pilot.py" "$checkpoint" assets/vision/mnist "records/p3_vlm_${SLURM_JOB_ID}.json"
    ;;
  probe|probe_cuda)
    if [[ "$phase" == probe ]]; then
      export CUDA_VISIBLE_DEVICES=""
    fi
    bank="$2"
    domain="$3"
    arm="$4"
    shift 4
    "${runner[@]}" "$code/decision_probe.py" "$bank" "$domain" "$panel" \
      "records/p1_${arm}_${bank}_${domain}_${SLURM_JOB_ID}.json" "$@"
    ;;
  training|vista_training|vista_cuda_training)
    if [[ "$phase" != vista_cuda_training ]]; then
      export CUDA_VISIBLE_DEVICES=""
    fi
    arm="$2"
    seed="$3"
    out="records/p2_${arm}_${seed}_${SLURM_JOB_ID}"
    gate_args=()
    if [[ "$phase" != training ]]; then
      gate_args=(--vista-gate "$4")
    fi
    if [[ "$phase" == vista_cuda_training ]]; then
      gate_args+=(--cuda)
    fi
    "${runner[@]}" "$code/invariance_train.py" "$arm" "$seed" "$panel" "$out.json" "${gate_args[@]}"
    for domain in optdigits mnist; do
      "${runner[@]}" "$code/decision_probe.py" 60101 "$domain" "$panel" \
        "records/p2_${arm}_${seed}_${domain}_${SLURM_JOB_ID}.json" \
        --checkpoint "$out.pt" --prompt-manifest "$code/p2_confirmation_prompts.json" --delays 0 8 --targeted "${gate_args[@]}"
    done
    ;;
  anchor)
    export CUDA_VISIBLE_DEVICES=""
    out="records/qv_replay_60101_62721_${SLURM_JOB_ID}"
    "${runner[@]}" "$code/invariance_train.py" qv 62721 "$panel" "$out.json" --replay-anchor
    for domain in optdigits mnist; do
      "${runner[@]}" "$code/decision_probe.py" 60101 "$domain" "$panel" \
        "records/p1_QV_60101_${domain}_${SLURM_JOB_ID}.json" \
        --checkpoint "$out.pt" --families 1 --delays 0 --mechanisms
    done
    ;;
  portability)
    export CUDA_VISIBLE_DEVICES=""
    "${runner[@]}" "$code/vista_recompile.py" 60101 "$panel" \
      "records/vista_recompile_60101_${SLURM_JOB_ID}.json" --run-cf-p1
    ;;
  vista_qv_mechanism)
    gate="$2"
    checkpoint="$3"
    test -s "$checkpoint"
    substep=(srun --exclusive -n 1 -c 2 --cpu-bind=threads)
    for domain in optdigits mnist; do
      "${substep[@]}" --output="p5v-$domain-${SLURM_JOB_ID}.log" \
        "${runner[@]}" "$code/decision_probe.py" 60101 "$domain" "$panel" \
        "records/p5v_QV_60101_${domain}_${SLURM_JOB_ID}.json" --vista-gate "$gate" \
        --checkpoint "$checkpoint" --families 1 --delays 0 --mechanisms --cuda &
      pilots+=("$!")
    done
    failed=0
    for child in "${pilots[@]}"; do
      wait "$child" || failed=1
    done
    exit "$failed"
    ;;
  vista_p2|vista_p2_cuda)
    vista_flags=()
    if [[ "$phase" == vista_p2_cuda ]]; then
      training=vista_cuda_training
      vista_flags=(--cuda)
    else
      export CUDA_VISIBLE_DEVICES=""
      training=vista_training
    fi
    gate="$2"
    substep=(srun --exclusive -n 1 -c 2 --cpu-bind=threads)
    for seed in 62721 62722 62723; do
      for arm in qv follow follow_invariance; do
        "${substep[@]}" --output="p2v-$arm-$seed-${SLURM_JOB_ID}.log" \
          bash "$code/vista.sbatch" "$training" "$arm" "$seed" "$gate" &
        pilots+=("$!")
      done
    done
    for domain in optdigits mnist; do
      "${substep[@]}" --output="p2v-CF-$domain-${SLURM_JOB_ID}.log" \
        "${runner[@]}" "$code/decision_probe.py" 60101 "$domain" "$panel" \
        "records/p2cf_${domain}_${SLURM_JOB_ID}.json" --vista-gate "$gate" \
        --prompt-manifest "$code/p2_confirmation_prompts.json" --delays 0 8 --targeted "${vista_flags[@]}" &
      pilots+=("$!")
    done
    failed=0
    for child in "${pilots[@]}"; do
      wait "$child" || failed=1
    done
    exit "$failed"
    ;;
  tiny_pilots|tiny_seeds)
    export CUDA_VISIBLE_DEVICES=""
    tiny_model=assets/replication/tinystories/pytorch_model.bin
    if [[ ! -s "$tiny_model" ]]; then
      transfer="$SCRATCH/wsp-vision-retrieval-20261224/vista-final-review-20261231/pytorch_model.bin"
      if [[ -s "$transfer" ]]; then
        ln -s "$transfer" "$tiny_model"
      fi
    fi
    printf '%s  %s\n' 41316d3bad3cf7766cbc36443a71c5ef05321a1c4fa14855df537998c6dad302 "$tiny_model" | sha256sum -c -
    substep=(srun --exclusive -n 1 -c 2 --cpu-bind=threads)
    if [[ "$phase" == tiny_pilots ]]; then
      for domain in optdigits mnist; do
        "${substep[@]}" --output="p1-$domain-${SLURM_JOB_ID}.log" bash "$code/vista.sbatch" \
          probe 60101 "$domain" CF --families 1 --delays 0 --mechanisms &
        pilots+=("$!")
      done
      seeds=(62721)
    else
      seeds=(62722 62723)
    fi
    for seed in "${seeds[@]}"; do
      for arm in qv follow follow_invariance; do
        "${substep[@]}" --output="p2-$arm-$seed-${SLURM_JOB_ID}.log" bash "$code/vista.sbatch" training "$arm" "$seed" &
        pilots+=("$!")
      done
    done
    failed=0
    for child in "${pilots[@]}"; do
      wait "$child" || failed=1
    done
    exit "$failed"
    ;;
  *)
    printf 'Unknown phase %s\n' "$phase" >&2
    exit 2
    ;;
esac
