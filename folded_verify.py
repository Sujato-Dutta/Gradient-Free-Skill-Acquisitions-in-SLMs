"""Reload the folded checkpoints and verify both stock input interfaces."""

import json
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch

from capacity_audit import check_generate, write_layouts
from capacity_data import fresh_scope
from capacity_pilot import ROOT
from geometric_vision import GeometricVision
from packed_scope import PackedScope
from pilot import write
from scope_circuit import carrier_basis
from scope_pilot import hash_file
from visual_pilot import load_digits


@torch.inference_mode()
def main():
    exp = Experiment()
    basis, _ = carrier_basis(exp)
    visual, scope = GeometricVision(exp, basis), PackedScope(exp, basis)
    original_vocab = exp.model.embed_out.weight.clone()
    prototype = json.loads((ROOT / "vision.json").read_text(encoding="utf-8"))
    images, _ = load_digits("optdigits.tes")
    subset = torch.tensor(prototype["optdigits_indices"][:24])
    result = {"cpu_ids": CPU_IDS, "checkpoints": {}}
    for name in ("folded", "folded_wide"):
        source = ROOT / f"{name}.json"
        if not source.exists():
            continue
        row = json.loads(source.read_text(encoding="utf-8"))
        root, amp = row["checkpoint"], row["selected"]["params"][0]
        write_layouts(root, visual, scope, amp)
        exp.model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.float32,
                                                        attn_implementation="eager").eval()
        assert exp.model.num_parameters() == 14067712 and torch.equal(exp.model.embed_out.weight, original_vocab)
        digits = check_generate(exp.model, visual.pack(images[subset])).tolist()
        scopes = check_generate(exp.model, scope.pack(fresh_scope()[:24], amp)).tolist()
        assert digits == row["visual"]["open_tokens"][:24]
        assert scopes == row["scope"]["open_tokens"][:24]
        result["checkpoints"][name] = {"parameters": exp.model.num_parameters(), "stock_generation_checks_per_task": 24,
                                       "unembedding_bitwise_preserved": True,
                                       "sha256": hash_file(Path(root) / "model.safetensors")}
    preserved = prototype["preserved"]
    assert {path: hash_file(path) for path in preserved} == preserved
    result["preserved_source_hashes"] = preserved
    write(ROOT / "folded_verify.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
