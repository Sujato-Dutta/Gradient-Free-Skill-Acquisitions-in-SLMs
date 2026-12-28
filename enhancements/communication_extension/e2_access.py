"""Separate attention access from value reconstruction in BabyLlama."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
import time

import numpy as np

from arr_followup import execution
from cpu_frozen_contexts import digit_aliases
from cpu_frozen_followup import require_cpu, write
from cpu_placement import HERE as PRIOR, prepare, source_programs, text_panels
from cpu_repair import gram, local_scores, muted_digit, protection, solve
from cpu_transport import collect, components, entries
from e1_bottleneck import rate_ratio
from e2_multihead import DESIGN as ORIGINAL, compile_value, ordered_heads, rewrite
from e3_accessibility import HERE, LOCKED, load_design
from e6_summary import summary, weights
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from visual_pilot import load_digits


DESIGN = HERE / "e2_access_design.json"


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


@contextmanager
def capture_attention(attention):
    record = {}

    def capture_positions(_module, args, kwargs):
        cos, sin = kwargs["position_embeddings"]
        record.update(cos=cos.detach().double(), sin=sin.detach().double())

    def capture_states(name):
        def save(_module, args, output):
            record["x"] = args[0].detach().double()
            record[name] = output.detach().double()
        return save

    def capture_mass(_module, _args, result):
        if result[1] is None:
            raise ValueError("The diagnostic requires eager attention weights")
        record["mass"] = result[1].detach().double()

    handles = [attention.register_forward_pre_hook(capture_positions, with_kwargs=True),
               attention.q_proj.register_forward_hook(capture_states("q")),
               attention.k_proj.register_forward_hook(capture_states("k")),
               attention.register_forward_hook(capture_mass)]
    try:
        yield record
    finally:
        for handle in handles:
            handle.remove()


def construction_attention(host, attention, inputs, heads):
    result = {name: [] for name in ("answer", "image", "q", "derivative", "mass")}
    with capture_attention(attention) as rec:
        for batch in inputs:
            host.forward(inputs_embeds=batch)
            x, cos, sin = (rec[k] for k in ("x", "cos", "sin"))
            if not torch.allclose(cos[:, 0], torch.ones_like(cos[:, 0])) or torch.count_nonzero(sin[:, 0]):
                raise ValueError("This fit assumes the raster occupies RoPE position zero")
            q = rotate(rec["q"].reshape(*x.shape[:2], -1, attention.head_dim)[:, -1, heads],
                       cos[:, -1, None], sin[:, -1, None])
            key = rec["k"].reshape(*x.shape[:2], -1, attention.head_dim).transpose(1, 2)[:, heads]
            key = rotate(key, cos[:, None], sin[:, None])
            mass = rec["mass"][:, heads, -1, :]
            other = mass[..., 1:]
            other = other / other.sum(-1, keepdim=True).clamp_min(1e-12)
            contrast = key[:, :, 0] - (other[..., None] * key[:, :, 1:]).sum(2)
            derivative = rotate(contrast, cos[:, -1, None], -sin[:, -1, None]) * attention.scaling
            values = (x[:, -1], x[:, 0], q, derivative, mass[..., 0])
            for name, value in zip(result, values, strict=True):
                result[name].append(value)
    return {k: torch.cat(v) for k, v in result.items()}


def indices_for(heads, width):
    return torch.tensor([h * width + i for h in heads for i in range(width)])


def access_corrections(host, attn, inputs, heads, base, key_guards, query_guards, target, fit):
    rows = indices_for(heads, attn.head_dim)
    x = base["image"]
    normal = gram(x) + fit["key_guard_weight"] * gram(key_guards)
    marker = solve(normal, x.mean(0), fit["ridge"])
    axis = torch.nn.functional.normalize(base["q"].mean(0), dim=-1)
    desired = torch.logit(torch.tensor(target, dtype=torch.float64))
    deficit = (desired - torch.logit(base["mass"].clamp(1e-7, 1 - 1e-7))).clamp(0, fit["max_logit_boost"])
    sensitivity = (x @ marker)[:, None] * (base["q"] * axis).sum(-1) * attn.scaling
    # Least-squares coefficient for half the construction log-odds deficit.
    key_scale = ((sensitivity * deficit / 2).sum(0) / sensitivity.square().sum(0).clamp_min(1e-8)).clamp_min(0)
    delta_k = marker[:, None] * (axis * key_scale[:, None]).flatten()
    with rewrite(attn.k_proj, rows, delta_k):
        changed = construction_attention(host, attn, inputs, heads)
    deficit_q = (desired - torch.logit(changed["mass"].clamp(1e-7, 1 - 1e-7))).clamp(0, fit["max_logit_boost"])
    direction = changed["derivative"]
    query_targets = direction * (deficit_q / direction.square().sum(-1).clamp_min(1e-8))[..., None]
    query = changed["answer"]
    normal_q = gram(query) + fit["query_guard_weight"] * gram(query_guards)
    delta_q = solve(normal_q, query.T @ query_targets.flatten(1) / len(query), fit["ridge"])
    return delta_q, delta_k, {"native_construction_mass": base["mass"].mean(0).tolist(),
                              "key_only_construction_mass": changed["mass"].mean(0).tolist(),
                              "query_frobenius": float(delta_q.norm()), "key_frobenius": float(delta_k.norm())}


def cases(host, identity, mixed, delays):
    period = host.tokenizer.encode(" .", add_special_tokens=False)
    if len(period) != 1:
        raise ValueError("Expected the campaign's one-token period")
    all_cases = [("identity", prompt, "") for prompt in identity] + [tuple(c) for c in mixed]
    for family, (name, prompt, continuation) in enumerate(all_cases):
        stem = host.tokenizer.encode(prompt, add_special_tokens=False)
        tail = host.tokenizer.encode(continuation, add_special_tokens=False) if continuation else []
        for delay in delays:
            yield (f"{name}/{family}/{delay}", period * delay + stem, tail)


@contextmanager
def diagnostic(attention, projection, rows, wanted, force, positions):
    if rows is None:
        yield
        return
    cache = {}

    def values(_module, _args, output):
        changed = output
        if wanted is not None:
            changed = output.clone()
            changed[:, 0, rows] += wanted.to(changed)
        cache["image"] = changed[:, 0, rows]
        return changed if wanted is not None else None

    def route(_module, args):
        result = args[0].clone()
        result[:, positions, rows] = cache["image"][:, None, :]
        return (result, *args[1:])

    handles = [attention.v_proj.register_forward_hook(values)]
    if force:
        handles.append(projection.register_forward_pre_hook(route))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def evaluate(host, attention, projection, raster, plan, rows=None, supplied=None, force=False):
    scores = {}
    hooks = {}
    on_raster = raster is not None

    def save_mass(_module, _args, output):
        hooks["mass"] = output[1][:, :, hooks["first"], 0].detach()

    handle = attention.register_forward_hook(save_mass) if on_raster else nullcontext()
    try:
        for key, stem, tail in plan:
            first = len(stem) - int(not on_raster)
            n_targets = max(1, len(tail))
            positions = slice(first, first + n_targets)
            hooks["first"] = first
            ids = host.input(torch.tensor(stem + tail)).unsqueeze(0)
            top, losses, mass = [], [], []
            batches = raster.split(24) if on_raster else (None,)
            for batch_index, batch in enumerate(batches):
                if batch is None:
                    inputs = ids
                    n = 1
                else:
                    n = len(batch)
                    inputs = torch.cat((batch, ids.expand(n, -1, -1)), dim=1)
                wanted = supplied[batch_index * 24:batch_index * 24 + n] if supplied is not None else None
                with diagnostic(attention, projection, rows, wanted, force, positions):
                    hidden = host.forward(inputs_embeds=inputs)[:, positions]
                logits = host.head(hidden)
                top.extend(logits[:, 0].argmax(-1).tolist())
                if tail:
                    actual = torch.tensor(tail).expand(n, -1)
                    nll = torch.nn.functional.cross_entropy(logits.flatten(0, 1), actual.flatten(), reduction="none")
                    losses.extend(nll.reshape(n, -1).mean(1).tolist())
                if on_raster:
                    mass.extend(hooks["mass"].tolist())
            scores[key] = {"top_ids": top, "nll": losses, "continuation_tokens": len(tail),
                           "native_image_mass_by_head": mass}
    finally:
        if on_raster:
            handle.remove()
    return scores


def measures(rows, baseline, gold, teacher, aliases, draw):
    report = {}
    for category in ("identity", "factual", "ignore", "distractor", "all_unrelated"):
        selected = [k for k in rows if (k.startswith(category + "/") or
                    (category == "all_unrelated" and not k.startswith("identity/")))]
        if not selected:
            continue
        top = np.array([rows[k]["top_ids"] for k in selected])
        emission = np.isin(top, aliases).mean(0)
        info = {"digit_emission": summary(draw @ emission)}
        if category == "identity":
            info["retrieval"] = summary(draw @ (top == gold).mean(0))
            placement = np.array([baseline[k]["top_ids"] for k in selected])
            info["retrieval_change_vs_placement"] = summary(
                draw @ ((top == gold).mean(0) - (placement == gold).mean(0)))
            info["teacher_agreement"] = summary(draw @ (top == teacher).mean(0))
        else:
            n = [rows[k]["continuation_tokens"] for k in selected]
            loss = np.average([rows[k]["nll"] for k in selected], weights=n, axis=0)
            before = np.average([baseline[k]["nll"] for k in selected], weights=n, axis=0)
            info["nll"] = summary(draw @ loss)
            info["excess_nll"] = summary(draw @ (loss - before))
            before_emits = np.isin([baseline[k]["top_ids"] for k in selected], aliases).mean(0)
            info["emission_change_vs_placement"] = summary(draw @ (emission - before_emits))
        info["attention_by_delay_and_head"] = {
            delay: np.mean([rows[key]["native_image_mass_by_head"] for key in selected if key.endswith("/" + delay)],
                           axis=(0, 1)).tolist() for delay in sorted({k.split("/")[-1] for k in selected}, key=int)}
        report[category] = info
    return report


def matched_forcing(arms, gain, gold, aliases, draw):
    keys = [f"{access}_attention_{value}_values/{gain:g}"
            for access, value in (("forced", "fitted"), ("native", "fitted"), ("forced", "supplied"))]
    first, native, supplied = [arms[key]["raw"] for key in keys]
    match = {}
    for category in ("identity", "factual", "ignore", "distractor"):
        select = [key for key in first if key.startswith(category + "/")]

        def per_image(rows):
            top = np.array([rows[key]["top_ids"] for key in select])
            if category == "identity":
                return {"retrieval": (top == gold).mean(0)}
            return {"digit_emission": np.isin(top, aliases).mean(0),
                    "nll": np.average([rows[key]["nll"] for key in select], axis=0,
                                      weights=[rows[key]["continuation_tokens"] for key in select])}

        target, control, ceiling = (per_image(rows) for rows in (first, native, supplied))
        match[category] = {
            "forced_fitted_minus_native_fitted": {k: summary(draw @ (v - control[k])) for k, v in target.items()},
            "forced_supplied_minus_forced_fitted": {k: summary(draw @ (ceiling[k] - v)) for k, v in target.items()},
        }
    return match


@torch.inference_mode()
def run(bank, panel_path, output):
    require_cpu()
    load_design()
    if digest(DESIGN) != DESIGN.with_suffix(".sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("E2 access design hash differs")
    if digest(ORIGINAL) != ORIGINAL.with_suffix(".sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("E2 original development design hash differs")
    start = time.perf_counter()
    spec, old = read(DESIGN), read(ORIGINAL)
    if bank not in spec["banks"]:
        raise ValueError("Unexpected access-repair bank")
    panel = torch.load(panel_path, weights_only=True, map_location="cpu")
    cohort = panel["cohorts"]
    if cohort != read(PRIOR / "placement_cohorts.json"):
        raise ValueError("Unexpected development cohort")
    host = StudyHost("babyllama")
    vocab = read(OUT / host.name / "layout.json")["vocab"]
    digits = torch.tensor(vocab["digit"])
    src = source_programs()
    places = read(PRIOR / "placement_protocol.json")["placements"]["one_block_earlier"]
    calibration = panel["calibration"]
    traces = trace(host, sentence_batches(host, calibration))
    text = text_panels(host, panel)
    port, image, axis, recovery, grouping, programs, guards = prepare(host, src, traces, vocab, panel, places)
    pixels, labels = load_digits("optdigits.tra")
    fit_ids, eval_ids = [cohort["digit_roles"][old[k]] for k in ("construction_role", "selection_role")]
    refs = cohort["digit_banks"][bank]
    hashes = cohort["digit_raster_sha256"]
    if {hashes[str(i)] for i in fit_ids + refs} & {hashes[str(i)] for i in eval_ids}:
        raise ValueError("Construction and evaluation rasters overlap")
    ref_labels = labels[refs]
    _, digit = src.vision.programs(pixels[refs], ref_labels, src.spec)
    digit["writes"] = axis[:, ref_labels].T * src.spec["gain"]
    fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {places[1]: digit}}, grouping, traces, guards, recovery)
    slots = fits[places[1]][0][:len(refs)]
    active_apply(recovery, fits, bindings)
    block = host.blocks[places[1]]
    _, attention, projection, groups = components(host)
    if groups != 1:
        raise ValueError("Shared K/V groups require a separate lowering")
    width = attention.head_dim
    out = projection.weight.T.reshape(-1, width, host.width).double()
    heads = list(range(len(out)))
    fit_prompt, fit_delays = old["fit_prompt"], old["fit_delays"]
    fit_raster, eval_raster = [image(pixels[idx], src.vision.mode) for idx in (fit_ids, eval_ids)]
    native_fit = collect(host, fit_raster, fit_prompt, fit_delays, slots, ref_labels, True)
    native_val = collect(host, eval_raster, old["selection_prompts"][0], (0,), slots, ref_labels, False)
    with muted_digit(block, slots):
        muted_fit = collect(host, fit_raster, fit_prompt, fit_delays, slots, ref_labels, False)
        muted_val = collect(host, eval_raster, old["selection_prompts"][0], (0,), slots, ref_labels, False)
    writes = (native_fit["after_prototypes_image"] - muted_fit["after_prototypes_image"]).double()
    target = writes[:len(fit_raster)]
    wanted = (native_val["after_prototypes_image"] - muted_val["after_prototypes_image"]).double()
    ranked = ordered_heads(out, writes, native_fit["attention_mass"].double())
    dot = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
    protected = protection(host, attention.v_proj, calibration, fit_raster, image(panel["garment_guards"], src.basis[:, 8]),
                           port.pack(src.dot.pack(dot)), 60307)
    x = native_fit["before_attention_image"][:len(fit_raster)].double()
    moment = gram(x) + old["protection_weight"] * gram(protected)
    regressed = solve(moment, x.T @ target / len(x), old["relative_ridge"])
    plan = list(cases(host, old["selection_prompts"], spec["mixed_cases"], spec["delays"]))
    identity_plan = [p for p in plan if p[0].startswith("identity/")]
    y = labels[eval_ids].numpy()
    gold, teacher = digits[y].numpy(), digits[native_val["vote"].argmax(-1)].numpy()
    alias_ids = digit_aliases(host).numpy()
    boot = spec["bootstrap"]
    draw = weights(np.random.default_rng(boot["seed"]), boot["draws"], [np.flatnonzero(y == d) for d in np.unique(y)])
    draw /= draw.sum(1, keepdims=True)
    frozen_baseline = evaluate(host, attention, projection, eval_raster, plan)
    report = {}

    def local():
        return local_scores(host, lambda z, marker: port.pack(z) if marker is None else image(z, marker),
                            src.vision.mode, src.basis[:, 8], src, panel, pixels[eval_ids], labels[eval_ids], vocab)

    base_local = local()
    candidates = {}

    def report_arm(name, selected, row_indices=None, provided=None, forced=False, permanent=False):
        print(bank, name, "start", flush=True)
        observed = evaluate(host, attention, projection, eval_raster, plan, row_indices, provided, forced)
        result = {"heads": selected, "diagnostic": forced or provided is not None,
                  "measured_image_mass": "weights before diagnostic override" if forced else "weights used by model",
                  "metrics": measures(observed, frozen_baseline, gold, teacher, alias_ids, draw), "raw": observed}
        if permanent:
            retention = text()
            local_after = local()
            loss = {k: (base_local[k]["greedy"]["correct"] - local_after[k]["greedy"]["correct"]) /
                       local_after[k]["greedy"]["n"] for k in base_local}
            result.update(retention=retention, local=local_after, local_losses=loss)
            if result["metrics"]["identity"]["retrieval"]["estimate"] >= .4:
                results = {}
                for key, payload in (("shifted", eval_raster.roll(len(eval_raster) // 10, dims=0)), ("text_only", None)):
                    compare = evaluate(host, attention, projection, payload, identity_plan)
                    results[key] = float(np.mean([np.asarray(v["top_ids"]) == gold for v in compare.values()]))
                with muted_digit(block, slots):
                    muted = evaluate(host, attention, projection, eval_raster, identity_plan)
                intact = np.array([observed[k]["top_ids"] for k, *_ in identity_plan])
                changed = np.array([v["top_ids"] for v in muted.values()])
                results["teacher_mute_drop"] = summary(draw @ ((intact == teacher).mean(0) -
                                                                (changed == teacher).mean(0)))
                result["controls"] = results
                result["passes_development"] = (result["metrics"]["identity"]["retrieval"]["estimate"] >
                                                max(results["shifted"], results["text_only"]) and
                                                results["teacher_mute_drop"]["estimate"] >= .30 and
                                                max(r["ci95"][1] for r in retention.values()) <= 1.05 and max(loss.values()) <= .03)
            else:
                result["passes_development"] = False
        report[name] = result
        print(bank, name, result["metrics"]["identity"]["retrieval"]["estimate"],
              result["metrics"]["all_unrelated"]["excess_nll"]["estimate"], flush=True)
        return result

    report["native_attention_native_values"] = {"heads": heads, "diagnostic": False, "local": base_local, "retention": text(),
                                                "metrics": measures(frozen_baseline, frozen_baseline, gold, teacher, alias_ids, draw),
                                                "raw": frozen_baseline}
    registered = [4]
    idx = indices_for(registered, width)
    image_target = wanted @ torch.linalg.pinv(out[4])
    frozen_fit = compile_value(regressed, out, registered, "joint")
    report_arm("forced_attention_native_values", registered, idx, forced=True)
    for gain in spec["value_gains"]:
        report_arm(f"native_attention_supplied_values/{gain:g}", registered, idx, image_target * gain)
        report_arm(f"forced_attention_supplied_values/{gain:g}", registered, idx, image_target * gain, forced=True)
        with rewrite(attention.v_proj, idx, frozen_fit * gain):
            report_arm(f"native_attention_fitted_values/{gain:g}", registered, permanent=True)
            report_arm(f"forced_attention_fitted_values/{gain:g}", registered, idx, forced=True)

    # The same construction states and protected rows are used at every head count.
    construction = list(entries(host, fit_raster, fit_prompt, fit_delays))
    guards_fit = protected.double()
    for count in (1, *spec["multi_head_counts"]):
        selected = registered if count == 1 else ranked[:count]
        row_idx = indices_for(selected, width)
        value = compile_value(regressed, out, selected, "joint")
        native_attention = construction_attention(host, attention, construction, selected)
        for target_mass in spec["access_targets"]:
            q, k, fit_record = access_corrections(host, attention, construction, selected, native_attention,
                                                  guards_fit, guards_fit, target_mass, spec["fit"])
            for gain in spec["value_gains"]:
                if count > 1:
                    comparator = f"multi_head_v/{count}/{gain:g}"
                    if comparator not in report:
                        with rewrite(attention.v_proj, row_idx, value * gain):
                            report_arm(comparator, selected, permanent=True)
                name = f"{'permanent_qk_fitted_values' if count == 1 else 'multi_head_qkv'}/{count}/{target_mass:g}/{gain:g}"
                with ExitStack() as restore:
                    restore.enter_context(rewrite(attention.q_proj, row_idx, q))
                    restore.enter_context(rewrite(attention.k_proj, row_idx, k))
                    restore.enter_context(rewrite(attention.v_proj, row_idx, value * gain))
                    arm = report_arm(name, selected, permanent=True)
                arm["construction"] = fit_record | {"target_mass": target_mass, "value_gain": gain,
                                                    "editable_parameter_count": 3 * len(row_idx) * host.width}
                if arm["passes_development"]:
                    candidates[name] = {"rows": row_idx, "q": q, "k": k, "v": value * gain}
    host.verify_head()
    if candidates:
        with output.with_suffix(".pt").open("xb") as stream:
            torch.save(candidates, stream)
    write(output, {"bank": bank, "execution": execution(), "checkpoint": host.identity,
                   "wall_seconds": time.perf_counter() - start, "design_sha256": digest(DESIGN),
                   "image_manifest_sha256": digest(LOCKED), "panel_sha256": digest(panel_path),
                   "construction_ids": fit_ids, "selection_ids": eval_ids, "labels": y.tolist(),
                   "gold_token_ids": gold.tolist(), "local_teacher_token_ids": teacher.tolist(),
                   "paired_forcing": {str(gain): matched_forcing(report, gain, gold, alias_ids, draw)
                                      for gain in spec["value_gains"]},
                   "heads_order": ranked, "arms": report, "eligible_weight_edits": list(candidates)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", choices=("60013", "60017"))
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.bank, args.panel, args.output)
