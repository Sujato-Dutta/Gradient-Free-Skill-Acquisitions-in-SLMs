"""Measure same-image counterfactual dependence at the answer and continuation."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time

import numpy as np

from cpu_frozen_contexts import digit_aliases
from cpu_frozen_followup import require_cpu, write
from cpu_repair import muted_digit
from cpu_transport import components
from e3_accessibility import LOCKED, installation, load_design
from e5_mixed import context_rows, load_pixels
from e5_supplement import rewrite
from inference import torch
from replication_inventory import digest
from replication_study import token_logits
from multimodal_hosts import read


def inference_device(model):
    return model.host.input.weight.device


def enable_cuda(model, edits, pixels, pad, prompt, tail):
    sample = pixels[:8]
    text = torch.tensor(pad + prompt + tail)
    position = len(pad) + len(prompt)
    positions = slice(position, position + max(len(tail), 1))

    def logits(pictures):
        stem = model.host.input(text.to(pictures.device))[None]
        embeddings = torch.cat((pictures, stem.expand(len(pictures), -1, -1)), dim=1)
        return forward(model, embeddings, positions)[0].cpu()

    with rewrite(model, edits):
        cpu = logits(sample)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model.host.model.to("cuda")
    with rewrite(model, edits):
        cuda = logits(sample.to("cuda"))
    torch.testing.assert_close(cuda, cpu, rtol=2e-4, atol=2e-3)
    if not torch.equal(cpu.argmax(dim=-1), cuda.argmax(dim=-1)):
        raise ValueError("CUDA parity changed top tokens on the fixed scoring fixture.")
    return {"max_absolute_logit_error": float((cuda - cpu).abs().max()), "sequences": len(sample)}


@contextmanager
def class_writes(model, mapping, match_norm):
    writes = model.block.writes
    slots = model.slots.to(writes.device)
    old = writes[:, slots].clone()
    new = model.per_class[:, mapping.to(model.per_class.device)].to(old)
    if match_norm:
        new = new * (old.norm(dim=0) / new.norm(dim=0).clamp_min(1e-12))
    writes[:, slots] = new
    try:
        yield
    finally:
        writes[:, slots] = old


def permutations():
    rng = np.random.default_rng(77821)
    result = {"cyclic_1": torch.arange(10).roll(-1)}
    canonical = np.arange(10)
    for i in range(2):
        while True:
            drawn = rng.permutation(10)
            shift = (drawn - canonical) % 10
            if np.all(shift != 0) and len(np.unique(shift)) > 1:
                result[f"heldout_permutation_{i + 1}"] = torch.from_numpy(drawn)
                break
    return result


def forward(model, embeddings, positions, *, additive_head=None):
    """Record per-head values and attention for the final layer."""
    block, attention, project, _ = components(model.host)
    head = model.span.start // attention.head_dim
    captured = {}

    def values(_module, _inputs, output):
        captured["value"] = output[:, :, model.span]

    def pattern(_module, _inputs, output):
        if len(output) < 2 or output[1].ndim != 4:
            raise RuntimeError("The GPT-Neo attention probabilities are unavailable")
        captured["attention"] = output[1][:, head, positions]

    def residual(_module, _inputs, output):
        captured["residual"] = (output[0] if isinstance(output, tuple) else output)[:, positions]

    def tweak(_module, inputs):
        changed = inputs[0].clone()
        changed[:, positions, model.span] += additive_head.to(changed)
        return (changed, *inputs[1:])

    handles = [attention.v_proj.register_forward_hook(values), attention.register_forward_hook(pattern),
               block.register_forward_hook(residual)]
    if additive_head is not None:
        handles.append(project.register_forward_pre_hook(tweak))
    try:
        hidden = model.host.forward(inputs_embeds=embeddings)[:, positions]
    finally:
        for hook in handles:
            hook.remove()
    logits = model.host.head(hidden)
    return logits, hidden, captured


def compare(base, altered, targets, designated, original, gold, aliases):
    p = base[0].double().log_softmax(dim=-1)
    q = altered[0].double().log_softmax(dim=-1)
    m = torch.logaddexp(p, q) - np.log(2)
    js = ((p.exp() * (p - m) + q.exp() * (q - m)).sum(dim=-1) * 0.5).clamp_min(0)
    top = altered[0][:, 0].argmax(-1)
    base_top = base[0][:, 0].argmax(-1)
    index = torch.arange(len(top), device=top.device)
    nll = None
    absolute_nll = None
    if targets.numel():
        ix = targets[None, :, None].expand(len(top), -1, -1)
        nll = (p.gather(-1, ix) - q.gather(-1, ix)).mean(dim=(1, 2)).tolist()
        absolute_nll = (-q.gather(-1, ix)).mean(dim=(1, 2)).tolist()
    return {
        "js_answer": js[:, 0].tolist(),
        "js_over_scored_positions": js.mean(dim=1).tolist(),
        "continuation_nll_change": nll,
        "absolute_continuation_nll": absolute_nll,
        "terminal_hidden_delta_l2": (altered[1][:, 0] - base[1][:, 0]).norm(dim=-1).tolist(),
        "answer_residual_delta_l2": (altered[2]["residual"][:, 0] - base[2]["residual"][:, 0]).norm(dim=-1).tolist(),
        "baseline_image_attention": base[2]["attention"][:, 0, 0].tolist(),
        "image_attention_change": (altered[2]["attention"][:, 0, 0] - base[2]["attention"][:, 0, 0]).tolist(),
        "top1_changed": (top != base_top).tolist(),
        "digit_emission": torch.isin(top, aliases).tolist(),
        "gold_retrieval": (top == gold).tolist(),
        "follows_target": (top == designated).tolist(),
        "sham_follows_target": (base_top == designated).tolist(),
        "target_minus_original_logit_change": (
            altered[0][index, 0, designated] - altered[0][index, 0, original]
            - base[0][index, 0, designated] + base[0][index, 0, original]
        ).tolist(),
    }


def score_take(model, pixels, pad, prompt, tail, maps, old_teacher, gold, aliases, mechanisms):
    stem = model.host.input(torch.tensor(pad + prompt + tail, device=pixels.device))[None]
    embeddings = torch.cat((pixels, stem.expand(len(pixels), -1, -1)), dim=1)
    first = len(pad) + len(prompt)
    positions = slice(first, first + max(1, len(tail)))
    old_tokens = model.digits[old_teacher]
    base = forward(model, embeddings, positions)
    args = torch.tensor(tail, dtype=torch.long, device=pixels.device), old_tokens, gold, aliases
    rows = {}
    for name, (mapping, norm_match) in maps.items():
        if name == "sham":
            changed = base
        else:
            with class_writes(model, mapping[model.bank_labels], norm_match):
                changed = forward(model, embeddings, positions)
        new_tokens = model.digits[mapping[old_teacher]]
        rows[name] = compare(base, changed, args[0], new_tokens, *args[1:])
        if mechanisms and name == "heldout_permutation_1_norm":
            q0, q1 = base[2], changed[2]
            attention_diff = q1["attention"] - q0["attention"]
            value_diff = q1["value"] - q0["value"]
            hold_attention = q0["attention"] @ value_diff
            hold_values = attention_diff @ q0["value"]
            for diag, delta in (("exchange_values_frozen_attention", hold_attention),
                                ("exchange_attention_frozen_values", hold_values)):
                rows[diag] = compare(base, forward(model, embeddings, positions, additive_head=delta),
                                     args[0], new_tokens, *args[1:])
            rows[name]["value_component_head_l2"] = hold_attention[:, 0].norm(dim=-1).tolist()
            rows[name]["attention_component_head_l2"] = hold_values[:, 0].norm(dim=-1).tolist()
            rows[name]["interaction_component_head_l2"] = (attention_diff @ value_diff)[:, 0].norm(dim=-1).tolist()
    if mechanisms:
        with muted_digit(model.block, model.slots):
            muted = forward(model, embeddings, positions)
        base_state = base[2]
        # Keep native routing and all text values. Remove only the image-position
        # value difference measured by comparing active and muted classifier states.
        visual_value_delta = muted[2]["value"][:, :1] - base_state["value"][:, :1]
        additive_head = base_state["attention"][..., :1] @ visual_value_delta
        changed = forward(model, embeddings, positions, additive_head=additive_head)
        rows["mute_classifier_specific_image_value"] = compare(base, changed, args[0], old_tokens, *args[1:])
    return rows


def mini_panel(prompts, count):
    """Pick deterministic evenly spaced families before reading any outcomes."""
    return {
        category: [items[i * len(items) // count] for i in range(count)]
        for category, items in prompts.items()
    }


def parameter_audit(model, edits):
    result = {"host_parameters": model.host.identity["parameters"], "mlp": {}, "attention": {}}
    for layer, slots in zip((3, 4), model.slot_ids, strict=True):
        old = model.host.initial[layer]
        new = model.host.blocks[layer].mlp.state_dict()
        row = {}
        for name, tensor in new.items():
            changed = tensor != old[name]
            if name in ("c_fc.weight", "c_fc.bias"):
                mask = torch.zeros(tensor.shape[0], dtype=torch.bool)
                mask[slots] = True
                compiled = changed[mask].sum()
                compensated = changed[~mask].sum()
            elif name == "c_proj.weight":
                mask = torch.zeros(tensor.shape[1], dtype=torch.bool)
                mask[slots] = True
                compiled = changed[:, mask].sum()
                compensated = changed[:, ~mask].sum()
            elif name == "c_proj.bias":
                compiled, compensated = 0, changed.sum()
            else:
                raise ValueError(f"Unexpected GPT-Neo MLP parameter {name}")
            row[name] = {"compiled_scalars_changed": int(compiled), "compensation_scalars_changed": int(compensated)}
        result["mlp"][str(layer)] = row
    _, attention, _, _ = components(model.host)
    for name, delta in edits.items():
        old = getattr(attention, f"{name}_proj").weight[model.span]
        effective = (old + delta.to(old)) - old
        result["attention"][name] = {"scalars_changed": int(torch.count_nonzero(effective)),
                                      "frobenius_norm": float(effective.norm())}
    return result


@torch.inference_mode()
def run(args, *, installed=None, frozen=None):
    require_cpu()
    _, manifest = frozen if frozen is not None else load_design()
    if installed is None and getattr(args, "vista_gate", None):
        from vista_recompile import audited_installation

        installed = audited_installation(args.bank, args.panel, args.vista_gate, retention=False)
    model, _, replay = installed if installed is not None else installation(args.bank, args.panel)
    pixels, ids, labels = load_pixels(model, manifest, args.domain)
    edits = {"v": model.delta.T}
    checkpoint = None
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (payload["bank"], payload["checkpoint_sha256"], payload["span"]) != (
            args.bank, model.host.identity["sha256"], [model.span.start, model.span.stop]
        ) or set(payload["edits"]) != {"q", "v"}:
            raise ValueError("Expected the same bank's verified QV checkpoint")
        if payload.get("portability_gate_sha256") != replay.get("portability_gate_sha256"):
            raise ValueError("QV checkpoint and scoring compile use different provenance.")
        checkpoint = digest(args.checkpoint)
        edits = payload["edits"]
    prompt_file = args.prompt_manifest
    if prompt_file is not None:
        fresh = read(prompt_file)
        original = {r["prompt"] for items in manifest["prompts"].values() for r in items}
        prior = {row[1] for items in manifest["probes"].values() for row in items}
        if set(fresh["prompts"]) != set(manifest["prompts"]) or any(
            row["prompt"] in original | prior for items in fresh["prompts"].values() for row in items
        ):
            raise ValueError("Additional prompt manifest overlaps construction or E5")
        plan = fresh["prompts"]
    else:
        plan = mini_panel(manifest["prompts"], args.families)
    identity = torch.arange(10)
    maps = {"sham": (identity, False)}
    for name, mapping in permutations().items():
        targeted = getattr(args, "targeted", False)
        if targeted and not name.startswith("heldout_permutation_"):
            continue
        if not targeted:
            maps[name] = mapping, False
        maps[f"{name}_norm"] = mapping, True
    start = time.perf_counter()
    values = {}
    verified = {}
    audit = parameter_audit(model, edits)
    parity = None
    contexts = list(context_rows(model.host, plan, args.delays))
    aliases = digit_aliases(model.host)
    with rewrite(model, edits):
        original, teacher = model.local(model.bank_labels, pixels)
        for name, (mapping, matched) in maps.items():
            bank_mapping = mapping[model.bank_labels]
            with class_writes(model, bank_mapping, matched):
                top = token_logits(model.host, pixels).argmax(1)
            verified[name] = ((top == model.digits[mapping[teacher]]) & (original == model.digits[teacher])).tolist()
    if getattr(args, "cuda", False):
        try:
            _, _, pad, prompt, tail = max(contexts, key=lambda row: len(row[2]) + len(row[3]) + len(row[4]))
            parity = enable_cuda(model, edits, pixels, pad, prompt, tail)
        except (AssertionError, ValueError) as exc:
            model.host.model.cpu()
            print(f"Using CPU scoring after CUDA parity failure: {exc}", flush=True)
            parity = {"cpu_fallback_reason": str(exc)}
    device = inference_device(model)
    score_pixels = pixels.to(device)
    model.digits = model.digits.to(device)
    model.bank_labels = model.bank_labels.to(device)
    targets = model.digits[labels.to(device)]
    teacher = teacher.to(device)
    aliases = aliases.to(device)
    maps = {name: (mapping.to(device), matched) for name, (mapping, matched) in maps.items()}
    with rewrite(model, edits):
        for key, category, pad, prompt, tail in contexts:
            pieces = [
                score_take(model, score_pixels[i:i+args.batch], pad, prompt, tail, maps,
                           teacher[i:i+args.batch], targets[i:i+args.batch], aliases, args.mechanisms)
                for i in range(0, len(ids), args.batch)
            ]
            values[key] = {
                name: {
                    field: None if results is None else sum((p[name][field] for p in pieces), [])
                    for field, results in row.items()
                }
                for name, row in pieces[0].items()
            }
            print(args.bank, args.domain, category, key, round(time.perf_counter() - start, 1), flush=True)
    if device.type == "cuda":
        model.host.model.cpu()
        model.digits = model.digits.cpu()
        model.bank_labels = model.bank_labels.cpu()
    model.host.verify_head()
    write(args.output, {
        "bank": args.bank, "domain": args.domain, "arm": "QV" if checkpoint else "CF",
        "qv_checkpoint_sha256": checkpoint, "manifest_sha256": digest(LOCKED), "replay": replay,
        "prompt_manifest_sha256": digest(prompt_file) if prompt_file else digest(LOCKED),
        "runtime_sec": time.perf_counter() - start, "image_ids": ids, "labels": labels.tolist(), "parameter_audit": audit,
        "scoring_device": device.type, "cuda_parity": parity,
        "original_top": original.tolist(), "original_vote": teacher.tolist(), "local_verified": verified,
        "permutations": {name: {"map": perm.tolist(), "norm_matched": norm} for name, (perm, norm) in maps.items()},
        "prompts": plan, "delays": args.delays, "predictions": values,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank")
    parser.add_argument("domain", choices=("optdigits", "mnist"))
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--families", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--delays", nargs="+", type=int, choices=(0, 2, 8), default=[0, 8])
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--prompt-manifest", type=Path)
    parser.add_argument("--targeted", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--vista-gate", type=Path)
    parser.add_argument("--mechanisms", action="store_true")
    run(parser.parse_args())
