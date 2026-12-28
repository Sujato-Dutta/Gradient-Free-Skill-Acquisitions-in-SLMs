"""Screen equal-budget joint, independent and random-head analytical edits."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import time

from arr_followup import execution
from cpu_frozen_followup import require_cpu, write
from cpu_placement import HERE as PRIOR, prepare, source_programs, text_panels
from cpu_repair import gram, local_scores, muted_digit, protection, solve
from cpu_transport import collect, components, entries
from e1_bottleneck import rate_ratio
from e3_accessibility import HERE, LOCKED, PROTOCOL, load_design
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from visual_pilot import load_digits


DESIGN = HERE / "e2_development_design.json"


def ordered_heads(o_rows, d, image_mass):
    """Greedy construction ordering; attention weights enter selection only."""
    chosen = []
    while len(chosen) != len(o_rows):
        outcomes = []
        for h in range(len(o_rows)):
            if h in chosen:
                continue
            heads = chosen + [h]
            block = o_rows[heads].flatten(0, 1)
            unit = torch.linalg.qr(block.T, mode="reduced").Q
            recovered = (d @ unit).square().sum(-1)
            support = image_mass[:, heads].mean(-1)
            outcomes.append((float((recovered * support).mean()), -h))
        chosen.append(-max(outcomes)[1])
    return chosen


def compile_value(regressed, o_rows, heads, mode):
    if mode == "independent":
        return torch.cat([regressed @ torch.linalg.pinv(o_rows[h]) for h in heads], dim=-1)
    return regressed @ torch.linalg.pinv(o_rows[heads].flatten(0, 1))


@contextmanager
def rewrite(value_module, indices, delta):
    weight = value_module.weight
    before = weight[indices].clone()
    weight[indices] = before + delta.T.float()
    try:
        yield
    finally:
        weight[indices] = before


def predictions(host, raster, digits, spec, condition="raster"):
    result = []
    if condition == "shuffled":
        raster = raster.roll(len(raster) // 10, dims=0)
    for prompt in spec["selection_prompts"]:
        for inputs in entries(host, raster, prompt, spec["selection_delays"]):
            if condition == "none":
                inputs = inputs[:, 1:]
            result.append(host.head(host.forward(inputs_embeds=inputs)[:, -1]).argmax(-1))
    return torch.cat(result).reshape(-1, len(raster))


def accuracy(tokens, target):
    return float((tokens == target).double().mean())


@torch.inference_mode()
def run(bank, panel_path, output):
    require_cpu()
    started = time.perf_counter()
    load_design()
    if DESIGN.with_suffix(".sha256").read_text(encoding="ascii").split()[0] != digest(DESIGN):
        raise ValueError("BabyLlama development screen specification changed")
    spec = read(DESIGN)
    panel = torch.load(panel_path, weights_only=True, map_location="cpu")
    cohort = panel["cohorts"]
    if cohort != read(PRIOR / "placement_cohorts.json"):
        raise ValueError("Unexpected development cohort")
    host = StudyHost("babyllama")
    vocab = read(OUT / host.name / "layout.json")["vocab"]
    digits = torch.tensor(vocab["digit"])
    src = source_programs()
    places = read(PRIOR / "placement_protocol.json")["placements"]["one_block_earlier"]
    traces = trace(host, sentence_batches(host, panel["calibration"]))
    text = text_panels(host, panel)
    port, image, axis, recovery, grouping, programs, guards = prepare(host, src, traces, vocab, panel, places)
    pixels, labels = load_digits("optdigits.tra")
    fit_ids, eval_ids = [cohort["digit_roles"][spec[role]] for role in ("construction_role", "selection_role")]
    refs = cohort["digit_banks"][bank]
    checks = cohort["digit_raster_sha256"]
    fit_hashes = {checks[str(i)] for i in fit_ids + refs}
    if fit_hashes & {checks[str(i)] for i in eval_ids}:
        raise ValueError("BabyLlama construction and selection overlap")
    bank_labels = labels[refs]
    _, digit = src.vision.programs(pixels[refs], bank_labels, src.spec)
    digit["writes"] = axis[:, bank_labels].T * src.spec["gain"]
    fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {places[1]: digit}},
                                        grouping, traces, guards, recovery)
    slots = fits[places[1]][0][:len(refs)]
    active_apply(recovery, fits, bindings)
    block = host.blocks[places[1]]
    _, attention, projection, groups = components(host)
    if groups != 1:
        raise ValueError("Unsupported shared key/value groups")
    width = attention.head_dim
    o_rows = projection.weight.T.reshape(-1, width, host.width).double()
    ref, raster = (image(pixels[ids], src.vision.mode) for ids in (fit_ids, eval_ids))
    truth = digits[labels[eval_ids]]
    fit = collect(host, ref, spec["fit_prompt"], spec["fit_delays"], slots, bank_labels, True)
    with muted_digit(block, slots):
        mute = collect(host, ref, spec["fit_prompt"], spec["fit_delays"], slots, bank_labels, False)
    construction_delta = (fit["after_prototypes_image"] - mute["after_prototypes_image"]).double()
    targets = construction_delta[:len(ref)]
    ranked = ordered_heads(o_rows, construction_delta, fit["attention_mass"].double())
    rng = torch.Generator().manual_seed(spec["random_head_seed"])
    random_heads = torch.randperm(len(o_rows), generator=rng).tolist()
    dot = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
    protected = protection(host, attention.v_proj, panel["calibration"], ref, image(panel["garment_guards"], src.basis[:, 8]),
                           port.pack(src.dot.pack(dot)), 60307)
    x = fit["before_attention_image"][:len(ref)].double()
    moment = gram(x) + spec["protection_weight"] * gram(protected)
    regressed = solve(moment, x.T @ targets / len(x), spec["relative_ridge"])
    teacher_fit = collect(host, raster, spec["selection_prompts"][0], (0,), slots, bank_labels, False)
    teacher = digits[teacher_fit["vote"].argmax(dim=-1)]

    def local():
        return local_scores(host, lambda z, marker: port.pack(z) if marker is None else image(z, marker),
                            src.vision.mode, src.basis[:, 8], src, panel, pixels[eval_ids], labels[eval_ids], vocab)

    base = {"accuracy": accuracy(predictions(host, raster, digits, spec), truth), "local": local(), "retention": text()}
    results = []
    candidate = None
    candidate_key = None
    for count in spec["head_counts"]:
        if count > len(o_rows):
            continue
        for mode_index, mode in enumerate(spec["modes"]):
            heads = (random_heads if mode == "joint_random" else ranked)[:count]
            change = compile_value(regressed, o_rows, heads, mode)
            indices = torch.tensor([h * width + i for h in heads for i in range(width)])
            train_error = rate_ratio(x @ change @ o_rows[heads].flatten(0, 1) - targets, targets)
            for gain in spec["gains"]:
                row = {"mode": mode, "heads": heads, "count": count, "gain": gain, "train_relative_error": train_error,
                       "edited_values": len(indices) * host.width, "local": None, "retention": None}
                edit = change * gain
                with rewrite(attention.v_proj, indices, edit):
                    top = predictions(host, raster, digits, spec)
                    row["accuracy"] = current = accuracy(top, truth)
                    row["first_failed"] = "accuracy" if current < .40 else None
                    if row["first_failed"] is None:
                        row["shuffled_accuracy"] = accuracy(predictions(host, raster, digits, spec, "shuffled"), truth)
                        row["text_only_accuracy"] = accuracy(predictions(host, raster, digits, spec, "none"), truth)
                        if current <= max(row["shuffled_accuracy"], row["text_only_accuracy"]):
                            row["first_failed"] = "input_controls"
                    if row["first_failed"] is None:
                        with muted_digit(block, slots):
                            muted = predictions(host, raster, digits, spec)
                        row["teacher_mute_drop"] = accuracy(top, teacher) - accuracy(muted, teacher)
                        if row["teacher_mute_drop"] < .30:
                            row["first_failed"] = "mute"
                    if row["first_failed"] is None:
                        row["local"] = local()
                        row["retention"] = text()
                        local_losses = {k: (base["local"][k]["greedy"]["correct"] - row["local"][k]["greedy"]["correct"]) /
                                        row["local"][k]["greedy"]["n"] for k in row["local"]}
                        row["local_losses"] = local_losses
                        if max(local_losses.values()) > .03:
                            row["first_failed"] = "local"
                        elif max(v["ci95"][1] for v in row["retention"].values()) > 1.05:
                            row["first_failed"] = "retention"
                results.append(row)
                print(bank, count, mode, gain, current, row["first_failed"], flush=True)
                if row["first_failed"] is None:
                    key = (current, -count, -gain, -mode_index)
                    if candidate_key is None or key > candidate_key:
                        candidate_key = key
                        candidate = {"indices": indices, "delta": edit, "trial": len(results) - 1}
    host.verify_head()
    if candidate is not None:
        with output.with_suffix(".pt").open("xb") as stream:
            torch.save(candidate, stream)
    write(output, {"host": host.identity, "bank": bank, "wall_sec": time.perf_counter() - started,
                   "hashes": {"design": digest(DESIGN), "protocol": digest(PROTOCOL), "locked": digest(LOCKED),
                              "panel": digest(panel_path)}, "execution": execution(), "baseline": base,
                   "fit_ids": fit_ids, "selection_ids": eval_ids, "selected_heads": ranked, "random_heads": random_heads,
                   "trials": results, "bank_candidate": candidate["trial"] if candidate is not None else None})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", choices=("60013", "60017"))
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.bank, args.panel, args.output)
