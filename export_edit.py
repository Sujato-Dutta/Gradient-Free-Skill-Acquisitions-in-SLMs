"""Export a frozen development-selected edit as an ordinary Transformers checkpoint."""

import argparse
import json
from pathlib import Path

from inference import AutoModelForCausalLM, Experiment, torch

from fetch_assets import MODEL_REVISION
from mechanisms import calibration, edit, gate_axis, leading_directions


def verify_gate(exp, tokens, candidate, stats, geometry):
    from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

    layer, head, plane = candidate["layer"], candidate["head"], geometry["plane"]
    model = exp.model.gpt_neox
    layer_input = exp.forward(tokens, output_hidden_states=True).hidden_states[layer]
    block = model.layers[layer]
    state = block.input_layernorm(layer_input)
    n_heads = exp.model.config.num_attention_heads
    d_head = exp.model.config.hidden_size // n_heads
    qkv = block.attention.query_key_value(state).view(1, tokens.shape[1], n_heads, 3, d_head)
    q = qkv[..., 0, :].transpose(1, 2)
    k = qkv[..., 1, :].transpose(1, 2)
    positions = torch.arange(tokens.shape[1])
    q, k = apply_rotary_pos_emb(q, k, *model.rotary_emb(state, positions[None, :]))
    rows = [plane, plane + len(model.rotary_emb.inv_freq)]
    observed = q[0, head][:, rows] @ k[0, head][:, rows].T / d_head ** 0.5
    nuisance = leading_directions(stats["number"], candidate.get("rank", 4))
    signal = (state[0].double() - stats["mean"]) @ gate_axis(stats, nuisance)
    lags = positions[:, None] - positions[None, :] - candidate["lag"]
    expected = candidate["gain"] * signal[None, :] * (geometry["rotary_frequency"] * lags.double()).cos()
    torch.testing.assert_close(observed.double(), expected, rtol=0, atol=1e-5)
    return float((observed - expected).abs().max())


def cache_error(model, examples, full_logits):
    prefix = model(examples[:, :-1], use_cache=True)
    cached = model(examples[:, -1:], past_key_values=prefix.past_key_values, use_cache=True).logits[:, -1]
    direct = full_logits[:, -1]
    torch.testing.assert_close(cached, direct, rtol=0, atol=1e-3)
    torch.testing.assert_close(cached.topk(5).indices, direct.topk(5).indices, rtol=0, atol=0)
    return float((cached - direct).abs().max())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/pilot.json"))
    parser.add_argument("--family", choices=("gate", "quotient", "phase"), default="gate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true", help="Verify the weights of an already exported model")
    args = parser.parse_args()
    if args.output.exists() and not args.verify_existing:
        raise FileExistsError(args.output)
    if args.verify_existing and not args.output.is_dir():
        raise FileNotFoundError(args.output)
    report = json.loads(args.results.read_text(encoding="utf-8"))
    if report["model_revision"] != MODEL_REVISION:
        raise ValueError("Pilot and exporter refer to different pretrained checkpoints")
    candidate = report["selected"][args.family]
    exp = Experiment()
    examples = exp.tokenizer("Near the libraries, the professor probably", return_tensors="pt").input_ids
    baseline = {name: weight.clone() for name, weight in exp.model.named_parameters()}
    native_cache_error = cache_error(exp.model, examples, exp.model(examples, use_cache=False).logits)
    moments = calibration(exp)
    with edit(exp, candidate, moments) as geometry:
        changed = {name: int((weight != baseline[name]).sum()) for name, weight in exp.model.named_parameters()
                   if not torch.equal(weight, baseline[name])}
        prefix = f"gpt_neox.layers.{candidate['layer']}.attention.query_key_value."
        if not changed or any(not name.startswith(prefix) for name in changed):
            raise AssertionError(changed)
        if args.family == "gate":
            geometry["max_plane_equation_error"] = verify_gate(exp, examples, candidate, moments[candidate["layer"]], geometry)
        reference = exp.model(examples, use_cache=False).logits
        if not args.verify_existing:
            exp.model.save_pretrained(args.output)
            exp.tokenizer.save_pretrained(args.output)
        reloaded = AutoModelForCausalLM.from_pretrained(
            args.output, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        ).eval()
        for name, weight in exp.model.named_parameters():
            torch.testing.assert_close(reloaded.get_parameter(name), weight, rtol=0, atol=0)
    actual = reloaded(examples, use_cache=False).logits
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    edited_cache_error = cache_error(reloaded, examples, actual)
    summary = {"model_revision": MODEL_REVISION, "edit": candidate, "geometry": geometry,
               "changed_entries": changed, "reload_max_abs_logit_difference": float((actual - reference).abs().max()),
               "baseline_kv_cache_max_abs_logit_difference": native_cache_error,
               "kv_cache_max_abs_logit_difference": edited_cache_error}
    (args.output / "edit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
