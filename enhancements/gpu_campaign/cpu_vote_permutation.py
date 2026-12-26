"""Check whether an autonomous suffix answer follows changes to the installed vote."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from arr_followup import execution
from cpu_placement import HERE, prepare, source_programs
from cpu_repair import d2_configurations, muted_digit, protection
from cpu_transport import collect, components, entries
from cpu_vote_probe import FIT_PROMPT
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from visual_pilot import load_digits


def select_gain(folder, sweep):
    runs = [read(folder / f"tinystories-{bank}.json") for bank in sweep["banks"]]
    for run, bank in zip(runs, sweep["banks"], strict=True):
        if run["bank"] != bank or run["protocol_sha256"] != digest(HERE / "low_gain_protocol.json"):
            raise ValueError("The decision records do not match the frozen gain sweep")
        if [trial["config"]["gain"] for trial in run["trials"]] != sweep["gains"]:
            raise ValueError("The decision sweep is incomplete")
    common = [rows for rows in zip(*(r["trials"] for r in runs), strict=True) if all(r["passed"] for r in rows)]
    if not common:
        raise ValueError("The causal test requires a passing gain on both banks")
    return max(common, key=lambda rows: (min(row["accuracy"] for row in rows), -rows[0]["config"]["gain"]))[0]["config"]["gain"]


def read_local(host, raster, block, slots, classes):
    outputs, votes = [], []

    def capture(_module, args):
        votes.append(args[0][:, 0, slots] @ classes)

    handle = block.out.register_forward_pre_hook(capture)
    try:
        for batch in raster.split(24):
            outputs.append(host.head(host.forward(inputs_embeds=batch)[:, -1]).argmax(dim=1))
    finally:
        handle.remove()
    return torch.cat(outputs), torch.cat(votes).argmax(dim=1)


def suffix(host, raster, protocol, *, text_only=False):
    outputs = []
    for batch in entries(host, raster, protocol["question"], protocol["delays"]):
        if text_only:
            batch = batch[:, 1:]
        outputs.append(host.head(host.forward(inputs_embeds=batch)[:, -1]).argmax(dim=1))
    return torch.cat(outputs).reshape(len(protocol["delays"]), len(raster))


def paired(difference, eligible, draws):
    if not eligible.any():
        return {"point": None, "ci95": [None, None]}
    weights = eligible.numpy().reshape(10, 20)
    values = difference.mean(dim=0).numpy().reshape(10, 20) * weights
    classes = np.arange(10)[None, :, None]
    count = weights[classes, draws].sum((1, 2))
    sum_drawn = values[classes, draws].sum((1, 2))
    means = sum_drawn[count > 0] / count[count > 0]
    return {"point": float(values.sum() / weights.sum()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


@torch.inference_mode()
def run(bank, sweep_folder, output):
    if not os.environ.get("SLURM_JOB_ID") or torch.get_num_threads() != 2:
        raise RuntimeError("The causal test requires two CPU threads under Slurm")
    path = HERE / "permutation_protocol.json"
    protocol = read(path)
    sweep = read(HERE / "low_gain_protocol.json")
    gain = select_gain(sweep_folder, sweep)
    original_path = HERE / "placement_protocol.json"
    original = read(original_path)
    repair = read(HERE / "repair_protocol.json")
    panel = torch.load(HERE / "placement_inputs.pt", map_location="cpu", weights_only=True)
    cohort = panel["cohorts"]
    if cohort["protocol_sha256"] != digest(original_path) or cohort["optdigits_train_sha256"] != digest(Path("assets/vision/optdigits.tra")):
        raise ValueError("The placement dataset no longer matches the frozen manifest")
    name = protocol["host"]
    host = StudyHost(name)
    vocab = read(OUT / name / "layout.json")["vocab"]
    digits = torch.tensor(vocab["digit"])
    source = source_programs()
    calibration = panel["calibration"]
    traces = trace(host, sentence_batches(host, calibration))
    places = original["placements"]["one_block_earlier"]
    port, image, axis, recovery, grouping, programs, guards = prepare(host, source, traces, vocab, panel, places)
    pixels, labels = load_digits("optdigits.tra")
    fit_ids, test_ids = (cohort["digit_roles"][role] for role in ("construction", protocol["cohort"]))
    refs = cohort["digit_banks"][bank]
    fit_raster, raster = (image(pixels[ids], source.vision.mode) for ids in (fit_ids, test_ids))
    bank_labels = labels[refs]
    target = labels[test_ids]
    if not torch.equal(target, torch.arange(10).repeat_interleave(20)):
        raise ValueError("The interval assumes the frozen balanced selection order")
    _, digit = source.vision.programs(pixels[refs], bank_labels, source.spec)
    digit["writes"] = axis[:, bank_labels].T * source.spec["gain"]
    layer = places[1]
    fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {layer: digit}}, grouping, traces, guards, recovery)
    record = read(Path("runs/3712433") / f"{name}.json")["results"]["one_block_earlier"][bank]
    if [fits[i][0].tolist() for i in places] != record["slot_indices"]:
        raise ValueError("Earlier placement slot sequence changed")
    active_apply(recovery, fits, bindings)
    block = host.blocks[layer]
    slots = fits[layer][0][:len(refs)]
    active = collect(host, fit_raster, FIT_PROMPT, (0,), slots, bank_labels, False)
    with muted_digit(block, slots):
        muted = collect(host, fit_raster, FIT_PROMPT, (0,), slots, bank_labels, False)
    apparel = image(panel["garment_guards"], source.basis[:, 8])
    operands = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
    guard = protection(host, components(host)[1].v_proj, calibration, fit_raster, apparel,
                       port.pack(source.dot.pack(operands)), repair["d1"]["calibration_seed"])
    spec = repair["d2"] | {"protection_weight": [sweep["protection_weight"]],
                           "relative_ridge": [sweep["relative_ridge"]], "gain": [gain]}
    _, apply, restore, _ = next(d2_configurations(host, active, muted, guard, sweep["value_head"], spec))
    apply()
    host.verify_head()
    original_writes = block.writes[:, slots].clone()
    per_class = torch.stack([original_writes[:, bank_labels == i][:, 0] for i in range(10)], dim=1)
    if not torch.equal(per_class[:, bank_labels], original_writes):
        raise ValueError("Prototype writes for the same class do not match")
    classes = torch.nn.functional.one_hot(bank_labels, num_classes=10).float()
    local, teacher = read_local(host, raster, block, slots, classes)
    baseline = suffix(host, raster, protocol)
    shuffled = suffix(host, raster.roll(20, dims=0), protocol)
    text_only = suffix(host, raster, protocol, text_only=True)
    with muted_digit(block, slots):
        removed = suffix(host, raster, protocol)
    draws = np.random.default_rng(protocol["bootstrap_seed"]).integers(0, 20, (protocol["bootstrap_draws"], 10, 20))
    all_images = torch.ones_like(target, dtype=torch.bool)
    following_loss = paired(((baseline == digits[teacher]).double() - (removed == digits[teacher]).double()), all_images, draws)
    reports = {}
    try:
        for shift in protocol["permutations"]:
            mapping = (bank_labels + shift) % 10
            block.writes[:, slots] = per_class[:, mapping]
            permuted, new_vote = read_local(host, raster, block, slots,
                                            torch.nn.functional.one_hot(mapping, num_classes=10).float())
            changed = suffix(host, raster, protocol)
            intended_class = (teacher + shift) % 10
            expected = digits[intended_class]
            verified = (local == digits[teacher]) & (permuted == expected) & (new_vote == intended_class)
            follows = changed == expected
            sham = baseline == expected
            n = int(verified.sum())
            conditional = float(follows[:, verified].double().mean()) if n else None
            gain_over_sham = paired(follows.double() - sham.double(), verified, draws)
            reports[str(shift)] = {"verified_local_switches": n, "all_image_following": float(follows.double().mean()),
                                   "verified_following": conditional, "gain_over_sham": gain_over_sham,
                                   "permuted_token_ids": changed.tolist(), "permuted_local_ids": permuted.tolist(),
                                   "permuted_teacher": new_vote.tolist(),
                                   "passed": conditional is not None and conditional >= protocol["minimum_suffix_following_on_verified_local_switches"]
                                             and gain_over_sham["ci95"][0] > 0}
    finally:
        block.writes[:, slots] = original_writes
    restored = suffix(host, raster, protocol)
    host.verify_head()
    restore()
    exact = torch.equal(restored, baseline)
    if not exact:
        raise ValueError("Restoring the original digit mapping changed suffix predictions")
    result = {"host": name, "bank": bank, "gain": gain, "execution": execution(), "n_images": len(target),
              "protocol_sha256": digest(path), "selection_ids": test_ids, "teacher": teacher.tolist(), "local_ids": local.tolist(),
              "baseline_suffix_ids": baseline.tolist(), "shuffled_suffix_ids": shuffled.tolist(),
              "text_only_suffix_ids": text_only.tolist(), "digit_writes_muted_suffix_ids": removed.tolist(),
              "baseline_accuracy": float((baseline == digits[target]).double().mean()), "source_removal_teacher_agreement_loss": following_loss,
              "restore_exact": exact, "permutations": reports,
              "passed": all(r["passed"] for r in reports.values()) and following_loss["ci95"][0] > 0}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(name, bank, f"gain={gain:g}",
          {shift: (r["verified_local_switches"], r["verified_following"]) for shift, r in reports.items()},
          f"passed={result['passed']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", choices=("60013", "60017"))
    parser.add_argument("sweep_folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.bank, args.sweep_folder, args.output)
