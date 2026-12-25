#!/bin/bash
#SBATCH --job-name=wsp-vision-stage
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "$SLURM_SUBMIT_DIR"

fetch() {
  local destination=$1 repo=$2 revision=$3 expected=$4
  mkdir -p -- "$(dirname "$destination")"
  if [[ ! -f "$destination" ]]; then
    local partial="$destination.$SLURM_JOB_ID.partial"
    curl --fail --silent --show-error --location --retry 2 --connect-timeout 30 \
      --proto '=https' --proto-redir '=https' \
      "https://huggingface.co/$repo/resolve/$revision/${destination##*/}" -o "$partial"
    printf '%s  %s\n' "$expected" "$partial" | sha256sum -c -
    mv -n -- "$partial" "$destination"
  fi
  printf '%s  %s\n' "$expected" "$destination" | sha256sum -c -
}

fetch assets/replication/babyllama/model.safetensors babylm/babyllama-10m-2024 \
  073b4258651a7a6268fc48e708cdbad6a20bddab 2360365ace2e8e88558b792dbbaf4c7347dc6e8680461260aaa7e88df7fd054d
fetch assets/replication/tinystories/pytorch_model.bin roneneldan/TinyStories-33M \
  2ad0a164221b7c4d21cac7c46aec74f6f98dbfc8 41316d3bad3cf7766cbc36443a71c5ef05321a1c4fa14855df537998c6dad302
