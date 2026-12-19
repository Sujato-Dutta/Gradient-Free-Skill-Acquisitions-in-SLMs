"""Test whether the selected rotary gate needs its distance factor."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

from inference import CPU_IDS, Experiment, torch

from agreement_data import blimp_prefix, controlled, syntaxgym
from fetch_assets import BLIMP, SYNTAXGYM
from mechanisms import calibration, edit
from pilot import CONTROLLED, TEST_VERBS, measurements, paired, write


@contextmanager
def neutralize_rotation(exp, candidate, plane):
    """Cancel native rotation on one Q/K plane in this diagnostic forward pass."""
    model = exp.model
    heads = model.config.num_attention_heads
    width = model.config.hidden_size // heads
    frequencies = model.gpt_neox.rotary_emb.inv_freq
    proj = model.gpt_neox.layers[candidate["layer"]].attention.query_key_value
    head, partner = candidate["head"], plane + len(frequencies)

    def undo(_module, _inputs, projected):
        shape = projected.shape
        qkv = projected.clone().view(*shape[:2], heads, 3, width)
        theta = torch.arange(shape[1], dtype=projected.dtype) * frequencies[plane]
        cos, sin = theta.cos()[None, :, None], theta.sin()[None, :, None]
        x, y = qkv[:, :, head, :2, plane].clone(), qkv[:, :, head, :2, partner].clone()
        qkv[:, :, head, :2, plane] = cos * x + sin * y
        qkv[:, :, head, :2, partner] = -sin * x + cos * y
        return qkv.view(shape)

    handle = proj.register_forward_hook(undo)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("results/pilot.json"))
    parser.add_argument("--output", type=Path, default=Path("results/routing_control.json"))
    args = parser.parse_args()
    prior = json.loads(args.pilot.read_text(encoding="utf-8"))
    candidate = prior["selected"]["gate"]
    baseline = prior["heldout"]["base"]["datasets"]
    original_gate = prior["heldout"]["gate"]["datasets"]
    exp = Experiment()
    moments = calibration(exp)
    datasets = {name: exp.encode(controlled(name, 48, TEST_VERBS)) for name in CONTROLLED}
    datasets.update({f"syntaxgym/{name}": exp.encode(syntaxgym(name)) for name in SYNTAXGYM})
    datasets.update({f"blimp_prefix/{name}": exp.encode(blimp_prefix(name)) for name in BLIMP[:2]})
    result = {"cpu_ids": CPU_IDS, "fixed_edit": candidate, "diagnostic": "content-only in the same RoPE plane", "datasets": {}}
    with edit(exp, candidate | {"lag": 0}, moments) as geometry:
        with neutralize_rotation(exp, candidate, geometry["plane"]):
            for name, rows in datasets.items():
                scores, _ = exp.score(rows)
                result["datasets"][name] = measurements(rows, scores) | {
                    "margins": scores.tolist(), "paired_to_base": paired(rows, torch.tensor(baseline[name]["margins"]), scores),
                    "paired_to_gate": paired(rows, torch.tensor(original_gate[name]["margins"]), scores),
                }
    result["selected_head_native_oracle"] = {}
    for name in CONTROLLED:
        rows = datasets[name]
        reference = torch.tensor(baseline[name]["margins"])
        record = {}
        for source in ("subject", "distractor"):
            scores, _ = exp.score(rows, oracle=(candidate["layer"], candidate["head"], source))
            record[source] = measurements(rows, scores) | {"paired_to_base": paired(rows, reference, scores)}
        result["selected_head_native_oracle"][name] = record
    write(args.output, result)
    print({name: (row["correct"], row["n"]) for name, row in result["datasets"].items()}, flush=True)


if __name__ == "__main__":
    main()
