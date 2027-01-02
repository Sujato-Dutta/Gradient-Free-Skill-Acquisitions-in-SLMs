#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc cuda python3
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
shopt -s nullglob
training="$1"
mechanism="$2"
code=enhancements/final_review
logs=( *-"$training".log *-"$mechanism".log )
records=( records/*_"$training"*.json records/*_"$mechanism"*.json records/p2_*_"$training".pt )
train_records=( records/p2_*_"$training"*.json records/p2cf_*_"$training".json )
probe_records=( records/p5v_*_"$mechanism".json )
base=(
  records/vista_recompile_60101_1293583.json
  records/vista_recompile_60101_1293583_optdigits.json
  records/vista_recompile_60101_1293583_mnist.json
)
if (( ${#train_records[@]} )); then
  output="records/p2_vista_summary_${SLURM_JOB_ID}.json"
  runtime/bin/python "$code/summarize_training.py" "$output" "${train_records[@]}"
  records+=("$output")
fi
if (( ${#probe_records[@]} )); then
  output="records/p5_vista_summary_${SLURM_JOB_ID}.json"
  runtime/bin/python "$code/summarize_probe.py" "$output" "${base[@]:1}" "${probe_records[@]}"
  records+=("$output")
fi
receipts="records/vista_final_${SLURM_JOB_ID}.sha256"
sha256sum "${base[@]}" "${records[@]}" "${logs[@]}" > "$receipts"
archive="records/vista_final_${SLURM_JOB_ID}.tar.gz"
tar -czf "$archive" "$receipts" "${base[@]}" "${records[@]}" "${logs[@]}"
sha256sum "$archive"
