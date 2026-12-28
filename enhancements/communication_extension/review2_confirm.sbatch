#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
runner=enhancements/communication_extension/review2_followup.sbatch
case "$1" in
  e7)
    methods=(selective_V selective_QV selective_QKV)
    method=${methods[SLURM_ARRAY_TASK_ID]}
    for seed in 62721 62722 62723; do
      bash "$runner" e7-fit 60101 "$method" "$seed"
    done
    ;;
  e8)
    banks=(60101 60103 60107 60109 60113)
    bank=${banks[SLURM_ARRAY_TASK_ID]}
    for domain in optdigits mnist; do
      bash "$runner" e8 "$bank" "$domain"
    done
    ;;
  *)
    echo "Unknown follow-up stage: $1" >&2
    exit 2
    ;;
esac
