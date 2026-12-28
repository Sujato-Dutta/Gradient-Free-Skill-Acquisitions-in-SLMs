#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root=enhancements/communication_extension/e9/qwen25_15b_fallback
mkdir -p "$root/records" "$root/hf_cache"
prefix=$(dirname "$(dirname "$(readlink -f "$CAMPAIGN_PYTHON")")")
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_DISABLE_XET=1 HF_HUB_ETAG_TIMEOUT=20 HF_HUB_DOWNLOAD_TIMEOUT=90
srun --ntasks=1 --cpus-per-task=2 "$CAMPAIGN_PYTHON" -u - "$root" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

root = Path(sys.argv[1])
protocol = json.loads((root / 'protocol.json').read_bytes())
snapshot = Path(snapshot_download(
    protocol['repo'], revision=protocol['revision'], cache_dir=root / 'hf_cache', max_workers=2,
    allow_patterns=['config.json', 'generation_config.json', 'tokenizer*.json',
                    'merges.txt', 'vocab.json', 'model.safetensors'],
))
hashes = {}
for source in sorted(snapshot.iterdir()):
    if source.is_file():
        with source.open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(chunk)
        hashes[source.name] = digest.hexdigest()
if hashes.get('model.safetensors') != protocol['weights_sha256'] or snapshot.name != protocol['revision']:
    raise ValueError('The downloaded checkpoint differs from the pinned release')
receipt = {'snapshot': str(snapshot.resolve()), 'sha256': hashes, 'revision': snapshot.name}
target = root / 'records' / 'checkpoint.json'
if target.exists():
    if json.loads(target.read_bytes()) != receipt:
        raise ValueError('Existing source receipt differs')
else:
    with target.open('x', encoding='utf-8') as output:
        json.dump(receipt, output, indent=2)
print(json.dumps(receipt), flush=True)
PY
