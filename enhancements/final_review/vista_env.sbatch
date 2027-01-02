#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc cuda python3
base="$PWD/runtime"
if [[ ! -x "$base/bin/python" ]]; then
  python3 -m venv --system-site-packages "$base"
fi
runtime="$base/bin/python"
if ! "$runtime" -c 'import torch; assert torch.__version__'; then
  "$runtime" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129
fi
if ! "$runtime" -c 'from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration; from PIL import Image; import tokenizers, safetensors, numpy'; then
  "$runtime" -m pip install 'transformers==4.56.2' pillow safetensors
fi
"$runtime" -c 'import torch, transformers, platform; from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration; print(platform.machine(),torch.__version__,transformers.__version__,torch.cuda.is_available())'
touch "$base/READY"
