"""Screen independent fixed-weight readers and value edits on the development banks."""

import argparse
from contextlib import contextmanager
from itertools import product
import json
import os
from pathlib import Path

from arr_followup import execution
from cpu_placement import HERE, prepare, source_programs, text_panels
from cpu_transport import collect, components, entries
from cpu_vote_probe import FIT_DELAYS, FIT_PROMPT, features
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import Reconstruction, sentence_batches, text_inputs
from replication_inventory import digest
from replication_study import active_apply, fit_bindings, task_metrics
from visual_pilot import load_digits


def gram(x):
    return (x.T @ x) / len(x)


def solve(matrix, target, ridge):
    relative = ridge * matrix.diag().mean().clamp_min(1e-12)
    return torch.linalg.solve(matrix + relative * torch.eye(len(matrix), dtype=matrix.dtype), target)


@contextmanager
def muted_digit(block, slots):
    original = block.writes[:, slots].clone()
    try:
        block.writes[:, slots] = 0
        yield
    finally:
        block.writes[:, slots] = original


def capture_inputs(host, module, batches, *, exclude_image=False):
    captured = []

    def hook(_module, args):
        captured.append(args[0].clone())

    handle = module.register_forward_pre_hook(hook)
    try:
        for batch in batches:
            host.forward(**batch)
    finally:
        handle.remove()
    if len(captured) != len(batches):
        raise ValueError("Expected one layer input per forward pass")
    return torch.cat([value[:, int(exclude_image):].reshape(-1, host.width) for value in captured]).double()


def protection(host, module, calibration, numerals, apparel, dot, seed):
    def take(x, rng):
        return x[torch.randperm(len(x), generator=rng)[:256]]

    rng = torch.Generator().manual_seed(seed)
    encoded = sentence_batches(host, calibration)
    tokens = [{"input_ids": text_inputs(host, batch)[0]} for batch in encoded]
    calibration_states = take(capture_inputs(host, module, tokens), rng)
    guarded = [take(capture_inputs(host, module, [{"inputs_embeds": batch} for batch in group.split(24)]), rng)
               for group in (apparel, dot)]
    questions = list(entries(host, numerals, FIT_PROMPT, FIT_DELAYS))
    unrelated = take(capture_inputs(host, module, [{"inputs_embeds": batch[:, 1:]} for batch in questions]), rng)
    if module is components(host)[1].v_proj:
        irrelevant = take(capture_inputs(host, module, [{"inputs_embeds": batch} for batch in questions], exclude_image=True), rng)
        return torch.cat((calibration_states, *guarded, unrelated, irrelevant))
    digits = take(capture_inputs(host, module, [{"inputs_embeds": batch} for batch in numerals.split(24)]), rng)
    return torch.cat((calibration_states, *guarded, unrelated, digits))


def suffix(host, pixels, labels, digits, protocol, condition):
    if condition == "shuffled":
        pixels = pixels.roll(len(labels) // 10, dims=0)
    predictions = []
    for batch in entries(host, pixels, protocol["screen_prompt"], protocol["screen_delays"]):
        if condition == "text_only":
            batch = batch[:, 1:]
        logits = host.head(host.forward(inputs_embeds=batch)[:, -1])
        predictions.append(torch.stack((logits.argmax(1), logits[:, digits].argmax(1)), dim=1))
    top, restricted = torch.cat(predictions).T
    truth = labels.repeat(len(protocol["screen_delays"]))
    return {"n": len(truth), "unrestricted": int((top == digits[truth]).sum()),
            "restricted": int((restricted == truth).sum()), "top_ids": top.tolist(),
            "restricted_labels": restricted.tolist()}


def local_scores(host, image, digit_marker, apparel_marker, src, panel, pixels, labels, vocab):
    operands = torch.rand((240, 6), generator=torch.Generator().manual_seed(16309), dtype=torch.float64) * 2 - 1
    targets = ((operands[:, :3] * operands[:, 3:]).sum(dim=1) > 0).long()
    return {"digit": task_metrics(host, image(pixels, digit_marker), labels, vocab["digit"]),
            "apparel": task_metrics(host, image(panel["garment_test"], apparel_marker),
                                    torch.arange(4).repeat_interleave(64), vocab["apparel"]),
            "dot": task_metrics(host, image(src.dot.pack(operands), None), targets, vocab["dot"])}


def d1_configurations(host, src, port, axis, recovery, states, votes, protected, spec):
    fit = recovery.fit(spec["final_slots"])
    block = recovery.block
    reconstruction = block.mlp.state_dict()
    original = {key: value.clone() for key, value in reconstruction.items()}
    x_mean = states.mean(dim=0)
    x = states - x_mean
    targets = torch.nn.functional.one_hot(votes.argmax(dim=-1), num_classes=10).double()
    targets_mean = targets.mean(dim=0)
    regularizer = gram(x)
    unit = None
    if block.entry.bias is None:
        unit = solve(gram(states), states.mean(dim=0), 0.001)

    def restore():
        block.mlp.load_state_dict(original)

    for rho, gain, quantile in product(spec["relative_ridge"], spec["gain"], spec["protected_score_quantile"]):
        plane = solve(regularizer, x.T @ (targets - targets_mean) / len(x), rho)
        intercept = targets_mean - x_mean @ plane
        # Calibrate a shared floor on the maximum of the ten class scores.
        score = protected @ plane + intercept
        floor = float(torch.quantile(score.amax(dim=1), quantile))
        offset = intercept - floor
        if unit is not None:
            plane = plane + unit[:, None] * offset
            offset = torch.zeros_like(offset)
        sharpness = spec["head_sharpness"]
        writes = axis * (port.scale * src.spec["gain"] * gain / sharpness)
        lowering = (plane.T * sharpness, offset * sharpness, writes, None if unit is None else unit.expand(10, -1))

        def apply(reconstruction_only=False, lowering=lowering):
            restore()
            recovery.apply(fit, [lowering])
            if reconstruction_only:
                block.writes[:, fit[0]] = 0

        yield {"ridge": rho, "gain": gain, "quantile": quantile, "gate_threshold": floor}, apply, restore, None


def d2_configurations(host, training, muted, protected, head, spec):
    _, attention, projection, groups = components(host)
    if groups != 1:
        raise ValueError("Editing a shared value group could affect other query heads")
    width = attention.head_dim
    span = slice(head * width, (head + 1) * width)
    native = attention.v_proj.weight[span].clone()
    write_slice = projection.weight[:, span].T.double()
    write_delta = training["after_prototypes_image"].double() - muted["after_prototypes_image"].double()
    target = write_delta @ torch.linalg.pinv(write_slice)
    x = training["before_attention_image"].double()
    protect_gram = gram(protected)
    task_gram = gram(x)
    rng = torch.Generator().manual_seed(spec["control_seed"])
    shuffle = torch.randperm(len(x), generator=rng)
    rotation = torch.linalg.qr(torch.randn((width, width), generator=rng, dtype=torch.float64)).Q

    def restore():
        attention.v_proj.weight[span] = native

    for weight, rho, gain in product(spec["protection_weight"], spec["relative_ridge"], spec["gain"]):
        normal = task_gram + weight * protect_gram
        delta = gain * solve(normal, x.T @ target / len(x), rho)

        def apply(control="analytical", delta=delta, normal=normal, rho=rho, gain=gain):
            change = delta
            if control == "shuffled_targets":
                change = gain * solve(normal, x.T @ target[shuffle] / len(x), rho)
            elif control == "random_matched":
                change = delta @ rotation
            attention.v_proj.weight[span] = native + change.T.float()

        residual = (x @ delta - gain * target).norm() / (gain * target.norm()).clamp_min(1e-12)
        yield {"protection_weight": weight, "ridge": rho, "gain": gain, "head": head,
               "relative_fit_error": float(residual), "edit_frobenius_norm": float(delta.norm())}, apply, restore, delta


def screen(host, options, protocol, score, local, compare, baseline):
    criteria = protocol["screen"]
    trials = []
    contenders = []
    for config, apply, restore, change in options:
        try:
            apply()
            image = score("image")
            accuracy = image["unrestricted"] / image["n"]
            row = {"config": config, "image": image, "accuracy": accuracy, "passed": False}
            if accuracy >= criteria["accuracy"]:
                shuffled = score("shuffled")
                gap = accuracy - shuffled["unrestricted"] / shuffled["n"]
                row.update(shuffled=shuffled, gap=gap)
                if gap >= criteria["shuffled_gap"]:
                    skills = local()
                    losses = {key: (baseline[key]["greedy"]["correct"] - trial["greedy"]["correct"]) / trial["greedy"]["n"]
                              for key, trial in skills.items()}
                    row.update(local=skills, local_loss=losses)
                    if max(losses.values()) <= criteria["local_maximum_loss"]:
                        retention = compare()
                        worst = max(panel["ppl_ratio"] for panel in retention.values())
                        row.update(retention=retention, worst_ppl_ratio=worst, passed=worst <= criteria["ppl_ratio"])
            row["trial"] = len(trials)
            trials.append(row)
            contenders.append((row, apply, restore, change))
            host.verify_head()
            print(host.name, config, f"accuracy={accuracy:.3f}", f"passed={row['passed']}", flush=True)
        finally:
            restore()
    best, apply, restore, change = max(contenders, key=lambda candidate: (candidate[0]["passed"], candidate[0]["accuracy"],
                                candidate[0].get("gap", -1), -candidate[0].get("worst_ppl_ratio", float("inf"))))
    return trials, best, apply, restore, change


def parameter_inventory(host):
    attention = components(host)[1]
    return {name: value.clone() for name, value in attention.state_dict().items()}


def evaluate_control(score):
    return {key: score(key) for key in ("image", "shuffled", "text_only")}


@torch.inference_mode()
def run(name, method, bank, output):
    if not os.environ.get("SLURM_JOB_ID") or torch.get_num_threads() != 2:
        raise RuntimeError("Analytical repairs require two CPU threads under Slurm")
    protocol_path = HERE / "repair_protocol.json"
    protocol = read(protocol_path)
    original_path = HERE / "placement_protocol.json"
    original = read(original_path)
    if protocol["fit_prompts"] != [FIT_PROMPT]:
        raise ValueError("Repair calibration prompt differs from the registered protocol")
    panel = torch.load(HERE / "placement_inputs.pt", map_location="cpu", weights_only=True)
    cohort = panel["cohorts"]
    if cohort["protocol_sha256"] != digest(original_path):
        raise ValueError("Placement cohort manifest mismatch")
    recorded = read(Path("runs/3712433") / f"{name}.json")["results"]["one_block_earlier"][bank]
    host = StudyHost(name)
    vocab = read(OUT / name / "layout.json")["vocab"]
    digits = torch.tensor(vocab["digit"])
    calibration = panel["calibration"]
    traces = trace(host, sentence_batches(host, calibration))
    compare = text_panels(host, panel)
    src = source_programs()
    places = original["placements"]["one_block_earlier"]
    port, pack_image, axis, recoveries, grouping, programs, guards = prepare(host, src, traces, vocab, panel, places)

    def pack(x, marker):
        return port.pack(x) if marker is None else pack_image(x, marker)

    pixels, labels = load_digits("optdigits.tra")
    fit_ids, test_ids = (cohort["digit_roles"][role] for role in ("construction", "pilot"))
    ref_ids = cohort["digit_banks"][bank]
    fit_raster, test_raster = (pack(pixels[ids], src.vision.mode) for ids in (fit_ids, test_ids))
    _, digit = src.vision.programs(pixels[ref_ids], labels[ref_ids], src.spec)
    digit["writes"] = axis[:, labels[ref_ids]].T * src.spec["gain"]
    fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {places[1]: digit}}, grouping, traces, guards, recoveries)
    if [fits[i][0].tolist() for i in places] != recorded["slot_indices"]:
        raise ValueError("Earlier placement slot sequence changed")
    active_apply(recoveries, fits, bindings)
    host.verify_head()
    attention_before = parameter_inventory(host)
    baseline_final_mlp = {key: value.clone() for key, value in host.blocks[5].mlp.state_dict().items()}
    digit_block = host.blocks[places[1]]
    digit_slots = fits[places[1]][0][:len(ref_ids)]
    bank_labels = labels[ref_ids]
    packed_guard = pack(panel["garment_guards"], src.basis[:, 8])
    dot_guards = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
    dot_guard = pack(src.dot.pack(dot_guards), None)
    rng_seed = protocol["d1"]["calibration_seed"]

    def score(condition):
        return suffix(host, test_raster, labels[test_ids], digits, protocol, condition)

    def local():
        return local_scores(host, pack, src.vision.mode, src.basis[:, 8], src, panel, pixels[test_ids], labels[test_ids], vocab)

    earlier = evaluate_control(score)
    baseline = local()
    spec = protocol[method]
    if method == "d1":
        raw, votes = features(host, fit_raster, digit_slots, bank_labels, FIT_PROMPT, FIT_DELAYS)
        guarded = protection(host, host.blocks[5].entry, calibration, fit_raster, packed_guard, dot_guard, rng_seed)
        # Reconstruction uses the same native final-layer calibration as the installer.
        recovery = Reconstruction(host.blocks[5], traces[5][0])
        options = d1_configurations(host, src, port, axis, recovery, raw, votes, guarded, spec)
    else:
        # A causal image state is shared across suffixes. Take one per construction image.
        correct = collect(host, fit_raster, FIT_PROMPT, (0,), digit_slots, bank_labels, False)
        with muted_digit(digit_block, digit_slots):
            muted = collect(host, fit_raster, FIT_PROMPT, (0,), digit_slots, bank_labels, False)
        v_proj = components(host)[1].v_proj
        guarded = protection(host, v_proj, calibration, fit_raster, packed_guard, dot_guard, rng_seed)
        options = d2_configurations(host, correct, muted, guarded, spec["selected_head"][name], spec)
    trials, best, apply, restore, change = screen(host, options, protocol, score, local, compare, baseline)
    try:
        apply()
        host.verify_head()
        attention_after = parameter_inventory(host)
        differences = [key for key in attention_before if not torch.equal(attention_before[key], attention_after[key])]
        if differences != ([] if method == "d1" else ["v_proj.weight"]):
            raise ValueError(f"Unexpected attention edits: {differences}")
        if change is not None:
            changed_rows = (attention_before["v_proj.weight"] != attention_after["v_proj.weight"]).any(dim=1).nonzero().flatten()
            selected = best["config"]["head"] * change.shape[1]
            if len(changed_rows) != change.shape[1] or int(changed_rows.min()) != selected or int(changed_rows.max()) != selected + len(changed_rows) - 1:
                raise ValueError("Value edits escaped the selected head")
            if any(not torch.equal(value, baseline_final_mlp[key]) for key, value in host.blocks[5].mlp.state_dict().items()):
                raise ValueError("The value-only repair changed the final MLP")
        selected_scores = evaluate_control(score)
        selected_local = local()
        selected_text = compare()
        payload = ({f"suffix.5.{key}": value.clone() for key, value in host.blocks[5].mlp.state_dict().items()}
                   if method == "d1" else {"final_attention.v_proj.weight": attention_after["v_proj.weight"]})
        with muted_digit(digit_block, digit_slots):
            mute = evaluate_control(score)
        if method == "d1":
            apply(reconstruction_only=True)
            controls = {"reader_muted": evaluate_control(score)}
        else:
            controls = {}
            for arm in ("shuffled_targets", "random_matched"):
                apply(arm)
                controls[arm] = evaluate_control(score)
    finally:
        restore()
    report = {"host": name, "method": method, "bank": bank, "execution": execution(),
              "cohort_sha256": digest(HERE / "placement_cohorts.json"), "protocol_sha256": digest(protocol_path),
              "trials": trials, "selected_trial": best["trial"], "passed": best["passed"],
              "selected": {"suffix": selected_scores, "local": selected_local, "retention": selected_text},
              "baseline": {"suffix": earlier, "local": baseline}, "controls": {"digit_writes_disabled": mute, **controls},
              "edited_attention_tensors": differences, "fixed_parameters": host.identity["parameters"]}
    if best["passed"]:
        path = output.with_suffix(".pt")
        with path.open("xb") as stream:
            torch.save(payload, stream)
        report["repair_artifact"] = {"path": path.as_posix(), "sha256": digest(path)}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("babyllama", "tinystories"))
    parser.add_argument("method", choices=("d1", "d2"))
    parser.add_argument("bank", choices=("60013", "60017"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.host, args.method, args.bank, args.output)
