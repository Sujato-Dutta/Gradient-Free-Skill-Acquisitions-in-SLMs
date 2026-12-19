"""Prospective matched-capacity study on the four explicitly named checkpoints."""

import argparse
import hashlib
import math
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

from inference import CPU_IDS, torch
from safetensors.torch import save_file

from pilot import write
from preservation import covariance
from replication_core import Host, Port, Reconstruction, sentence_batches, text_nll, trace
from replication_data import dot_sets, grammar, image_sets, pack_scope, scope_rows, texts
from replication_inventory import MODELS, OUTPUT, digest, inspect
from replication_programs import Programs
from validation import read, verify_archive


DOSES = (0.08, 0.24, 0.48, 0.72)
TIERS = (40, 80, 160)
MARGIN = 1.05
PROTOCOL = OUTPUT / "protocol_v2.json"
FILES = ("replication_core.py", "replication_data.py", "replication_programs.py", "replication_study.py")


def pair_text(current, native, counts):
    delta = current - native
    grouped = torch.randint(len(delta), (3000, len(delta)), generator=torch.Generator().manual_seed(66941))
    ratios = (delta[grouped].sum(dim=1) / counts[grouped].sum(dim=1)).exp()
    interval = torch.quantile(ratios, torch.tensor([0.025, 0.975], dtype=ratios.dtype))
    return {"ppl_ratio": float((delta.sum() / counts.sum()).exp()), "ci95": interval.tolist(),
            "nll_delta": float(delta.sum() / counts.sum()), "nll_sum_by_sentence": current.tolist()}


def accuracy(actual, expected, choices=False):
    correct = (actual == expected).tolist()
    return {"n": len(correct), "correct": sum(correct), "per_item": correct, "forced_choice": choices}


def boot_accuracy(current, baseline):
    difference = torch.tensor(current, dtype=torch.float64) - torch.tensor(baseline, dtype=torch.float64)
    ids = torch.randint(len(difference), (3000, len(difference)), generator=torch.Generator().manual_seed(83017))
    ci = torch.quantile(difference[ids].mean(dim=1), torch.tensor([0.025, 0.975], dtype=difference.dtype))
    return {"delta": float(difference.mean()), "ci95": ci.tolist()}


def token_logits(host, inputs):
    return torch.cat([host.head(host.forward(inputs_embeds=group)[:, -1]) for group in inputs.split(24)])


def task_metrics(host, inputs, expected, token_ids):
    scores = token_logits(host, inputs)
    ids = torch.tensor(token_ids)
    return {"greedy": accuracy(scores.argmax(dim=1), ids[expected]),
            "choice": accuracy(scores[:, ids].argmax(dim=1), expected, choices=True)}


@contextmanager
def virtual_pruning(recovery, chosen):
    handles = []
    for layer, fit in chosen.items():
        rebuild = recovery[layer]
        idx, keep, update, bias = fit
        deleted = rebuild.native[:, idx].float()
        update = update.float()
        bias = None if bias is None else bias.float()
        def changed(_module, inputs, output, idx=idx, keep=keep, update=update, bias=bias, deleted=deleted):
            activation = inputs[0]
            correction = activation[..., keep] @ update.T - activation[..., idx] @ deleted.T
            return output + correction if bias is None else output + correction + bias
        handles.append(rebuild.block.out.register_forward_hook(changed))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def capacity_fit(recovery, counts):
    return {layer: recovery[layer].fit(count) for layer, count in counts.items() if count}


def energy(recovery, fit, probe):
    details = {}
    for i, parameters in fit.items():
        response = recovery[i].error(parameters, probe[i][0])
        local = response.square().mean()
        signal = probe[i][2].square().mean().clamp_min(1e-14)
        details[str(i)] = {"mse": float(local), "relative_mse": float(local / signal), "count": len(parameters[0])}
    return sum(row["relative_mse"] for row in details.values()), details


def effective_rank(features):
    centered = features - features.mean(dim=0)
    transposed = centered.T if centered.shape[1] < centered.shape[0] else centered
    spectrum = torch.linalg.eigvalsh(covariance(transposed)).clamp_min(0)
    mass = spectrum / spectrum.sum().clamp_min(1e-14)
    return float((-mass * mass.clamp_min(1e-30).log()).sum().exp())


def protocol():
    training, screen, heldout = texts()
    if set(training) & set(screen) or set(screen) & set(heldout) or set(training) & set(heldout):
        raise ValueError("Text cohorts overlap")
    image = image_sets()
    language = grammar()
    checked = {"text": [hashlib.sha256("\n".join(section).encode()).hexdigest()
                        for section in (training, screen, heldout)],
               "vision_ids": {name: group[2].tolist() for name, group in image.items()},
               "language_ids": {name: [item[-1] for item in group] for name, group in language.items()},
               "code": {name: digest(Path(name)) for name in FILES}}
    return {"models": list(MODELS), "cpu_ids": CPU_IDS, "relative_doses": list(DOSES), "visual_bank_sizes": list(TIERS),
            "amendment": "Import the covariance function in the descriptive rank diagnostic. The first attempt stopped before forecasts or weight edits.",
            "hashed_inputs": checked, "host_budget": MARGIN, "circuit_retention_reference": "same-host isolated at the 80-template tier",
            "statistics": "paired sentence bootstrap for text and paired examples for language; descriptive across four checkpoints",
            "forecast": "Pythia-only nonnegative fit from normalized local reconstruction energy to virtual host-only delta NLL. Compare width-only and unedited forecasts on three other architectures.",
            "reasoning": "Balanced same-image lexical numeral questions about one image. Test correct and false references, shuffled pixels, removed internal votes, and held-out phrasings."}


def lexical_bench(host, cohorts, native=None):
    result = {}
    for name, rows in cohorts.items():
        text = [sent for a, b, _ in rows for sent in (a, b)]
        loss, _ = text_nll(host, sentence_batches(host, text))
        actual = (loss[::2] < loss[1::2]).tolist()
        result[name] = {"correct": sum(actual), "n": len(actual), "decisions": actual}
        if native is not None:
            result[name]["paired"] = boot_accuracy(actual, native[name]["decisions"])
    return result


def latency(host, documents, modal):
    tokens = host.padded([row[:48] for row in host.tokenizer(documents[:4], add_special_tokens=False).input_ids])
    cases = {"text_prefill": {"input_ids": tokens}, "modal_one_token": {"inputs_embeds": modal[:4]}}
    recorded = {}
    for name, input_ in cases.items():
        def forward():
            return host.head(host.forward(**input_)[:, -1])
        forward()
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            forward()
            samples.append(time.perf_counter() - start)
        recorded[name] = {"median_seconds": statistics.median(samples), "trials": samples}
    return recorded


def make_tasks(programs, port, datasets):
    mapped = {"vision": {}, "scope": {}, "dot": {}}
    for name, (raw, labels, _) in datasets.items():
        mapped["vision"][name] = port.pack(programs.vision.pack(raw)), labels
    for name, extended in (("typed", False), ("deep", True)):
        rows = scope_rows(extended)
        raw = pack_scope(programs.scope, [x for x, _ in rows], programs.amplitude)
        mapped["scope"][name] = port.pack(raw), torch.tensor([y for _, y in rows])
    for name, operands in dot_sets().items():
        target = ((operands[:, :3] * operands[:, 3:]).sum(dim=1) > 0).long()
        mapped["dot"][name] = port.pack(programs.dot.pack(operands)), target
    return mapped


def task_results(host, inputs, modes, vocab):
    return {task: {name: task_metrics(host, embeds, truth, vocab["digits" if task == "vision" else "boolean"])
                   for name, (embeds, truth) in inputs[task].items()} for task in modes}


def fit_bindings(host, port, programs, layer_bundle, calibration, protected, recovery):
    begun = time.perf_counter()
    fit = capacity_fit(recovery, {i: sum(len(programs[mode][i]["rows"]) for mode in modes)
                                 for i, modes in layer_bundle.items()})
    bindings, evidence = {}, {}
    for layer, modes in layer_bundle.items():
        bindings[layer], evidence[str(layer)] = [], {}
        for mode in modes:
            foreign = [groups[layer][1] for tag, groups in protected.items() if mode != tag]
            norm = torch.cat([calibration[layer][1]] + foreign)
            compiled, gate = port.lift(layer, programs[mode][layer], norm)
            bindings[layer].append(compiled)
            evidence[str(layer)][mode] = gate
    return fit, bindings, evidence, time.perf_counter() - begun


def active_apply(recovery, fit, bindings):
    for layer, parameters in fit.items():
        recovery[layer].apply(parameters, None if bindings is None else bindings[layer])


def reasoning(host, programs, port, pixels, labels, vocab, mode_layers, fit, bindings):
    n = 60
    images = pixels[:n].repeat(2, 1)
    foil_gen = torch.Generator().manual_seed(17331)
    references = torch.cat((labels[:n], (labels[:n] + torch.randint(1, 10, (n,), generator=foil_gen)) % 10))
    templates = ("Does the picture show {digit}?", "Is the numeral here {digit}?",
                 "Could this handwritten figure be {digit}?", "Does the raster represent {digit}?")
    questions = [templates[(i % n) % len(templates)].format(digit=int(d)) for i, d in enumerate(references)]
    expected = torch.cat((torch.ones(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)))
    cues, codes = programs.lexical_question(host, port, images, questions, vocab["digits"])
    prior = task_metrics(host, cues, expected, vocab["boolean"])
    active_apply(mode_layers, fit, bindings)
    measured = task_metrics(host, cues, expected, vocab["boolean"])
    permutation = torch.randperm(n, generator=torch.Generator().manual_seed(28129))
    scrambled, _ = programs.lexical_question(host, port, pixels[:n][permutation].repeat(2, 1), questions, vocab["digits"])
    counter = task_metrics(host, scrambled, expected, vocab["boolean"])
    # Muting the recognition writes retains the question and final predicate.
    layer = 4
    slots = fit[layer][0]
    old = host.blocks[layer].writes[:, slots].clone()
    host.blocks[layer].writes[:, slots] = 0
    knockout = task_metrics(host, cues, expected, vocab["boolean"])
    host.blocks[layer].writes[:, slots] = old
    return {"typed_reference_probe": int((codes.argmax(dim=1) == references).sum()), "n": len(references),
            "native": prior, "installed": measured, "shuffled_images": counter, "vote_writer_knockout": knockout,
            "greedy_shuffled_delta": boot_accuracy(measured["greedy"]["per_item"], counter["greedy"]["per_item"])}


def save_joint_overlay(host, folder, port, vocab):
    tensors = {f"suffix.{i}.{name}": tensor.contiguous() for i, block in host.blocks.items()
               for name, tensor in block.mlp.state_dict().items()
               if name in host.initial[i] and not torch.equal(tensor, host.initial[i][name])}
    path = folder / "joint80_overlay.safetensors"
    save_file(tensors, path)
    write(folder / "joint80_layout.json", {"model": host.name, "vocab": vocab, "port": port.map.tolist(),
          "input_scale": port.scale, "homogeneous_scale": port.homogeneous_scale,
          "homogeneous_axis": None if port.homogeneous is None else port.homogeneous.tolist()})
    return {"file": path.as_posix(), "sha256": digest(path), "changed_existing_tensors": len(tensors)}


@torch.inference_mode()
def execute(name, config):
    folder = OUTPUT / name
    if (folder / "results.json").exists():
        print(name, "already completed", flush=True)
        return
    if len(CPU_IDS) != 2 or torch.get_num_threads() != 2:
        raise RuntimeError("This study requires exactly two available logical CPU cores")
    headers = read(OUTPUT / "header_inventory.json")["checkpoints"]
    identity = inspect(name)
    if identity["parameters"] != headers[name]["parameters"] or identity["checkpoint_sha256"] != headers[name]["checkpoint_sha256"]:
        raise AssertionError(f"Loaded files disagree with the prior exact-count inventory for {name}")
    setup_start = time.perf_counter()
    host = Host(name, identity["parameters"])
    programs = Programs()
    calibration_text, probe_text, withheld_text = texts()
    calibration = trace(host, sentence_batches(host, calibration_text))
    screen_batch = sentence_batches(host, probe_text)
    probe = trace(host, screen_batch)
    port = Port(host, programs.basis, calibration)
    recovery = {i: Reconstruction(host.blocks[i], tracks[0]) for i, tracks in calibration.items()}
    screening_native, screening_n = text_nll(host, screen_batch)
    curve = {}
    fits = {}
    for dose in DOSES:
        allocation = {layer: max(1, round(len(recover.order) * dose)) for layer, recover in recovery.items()}
        fit = capacity_fit(recovery, allocation)
        value, detail = energy(recovery, fit, probe)
        fits[str(dose)] = fit
        curve[str(dose)] = {"counts": allocation, "energy": value, "layer_energy": detail}
        if name == "pythia":
            with virtual_pruning(recovery, fit):
                measured, _ = text_nll(host, screen_batch)
            curve[str(dose)]["virtual_delta_nll"] = float((measured - screening_native).sum() / screening_n.sum())
    if name == "pythia":
        x = [point["energy"] for point in curve.values()]
        y = [point["virtual_delta_nll"] for point in curve.values()]
        coefficient = max(0, sum(a * b for a, b in zip(x, y, strict=True)) / max(1e-15, sum(a * a for a in x)))
        order = {dose: point["virtual_delta_nll"] for dose, point in curve.items()}
        write(OUTPUT / "transfer_coefficient.json", {"coefficient": coefficient, "width_only": order,
               "fit_source": "pre-edit virtual host-only interventions on Pythia, 40 training-split probe sentences"})
    learned = read(OUTPUT / "transfer_coefficient.json")
    coefficient = learned["coefficient"]
    for dose, point in curve.items():
        point["predicted_ppl_ratio"] = math.exp(min(40, coefficient * point["energy"]))
        point["width_only_ppl_ratio"] = math.exp(learned["width_only"][dose])
    forecast = {"model": identity, "protocol_sha256": digest(PROTOCOL), "curve": curve,
                "pretrained_properties": {str(i): {"activation_effective_rank": effective_rank(track[0]),
                    "residual_rms": float(track[2].square().mean().sqrt()), "intermediate_size": track[0].shape[1]}
                    for i, track in calibration.items()}}
    if (folder / "forecast.json").exists():
        if read(folder / "forecast.json") != read_json_safe(forecast):
            raise ValueError("Rebuilt forecast differs from the prospective record")
    else:
        write(folder / "forecast.json", forecast)
    print(name, "forecasts frozen", flush=True)
    setup_seconds = time.perf_counter() - setup_start

    heldout = sentence_batches(host, withheld_text)
    native, counts = text_nll(host, heldout)
    dataset = image_sets()
    tasks = make_tasks(programs, port, dataset)
    language = grammar()
    baseline_language = lexical_bench(host, language)
    source_latency = latency(host, withheld_text, next(iter(tasks["vision"].values()))[0])
    results = {"setup_wall_seconds": setup_seconds, "forecast_sha256": digest(folder / "forecast.json"),
               "native_text_ppl": float((native.sum() / counts.sum()).exp()), "host_only_curve": {},
               "native_language": baseline_language, "installations": {}, "native_latency": source_latency}
    for dose, fit in fits.items():
        host.reset()
        tick = time.perf_counter()
        active_apply(recovery, fit, None)
        applied = time.perf_counter() - tick
        measured, _ = text_nll(host, heldout)
        results["host_only_curve"][dose] = pair_text(measured, native, counts) | {"apply_seconds": applied}
        print(name, "host capacity", dose, results["host_only_curve"][dose]["ppl_ratio"], flush=True)
    write(folder / "host_curve.json", results["host_only_curve"])
    fits.clear()
    host.reset()
    protected = {key: trace(host, None, packed) for key, packed in programs.protected(port).items()}
    canonical, vocab, lexical_margins = programs.compile(host, port, 80)
    results["lexical_token_ids"] = vocab
    results["lexical_direction_margins"] = lexical_margins
    results["native_task_scores"] = task_results(host, tasks, ("scope", "vision", "dot"), vocab)
    plans = [(mode, 80, (mode,)) for mode in ("scope", "vision", "dot")] + [
        (f"joint{tier}", tier, ("scope", "vision", "dot")) for tier in TIERS]
    plans.append(("qa", 80, ("qa",)))
    for title, size, modes in plans:
        path = folder / f"{title}.json"
        if path.exists():
            results["installations"][title] = read(path)
            continue
        tick = time.perf_counter()
        host.reset()
        layer_programs = canonical if size == 80 else programs.compile(host, port, size)[0]
        grouping = {i: [mode for mode in modes if i in layer_programs[mode]] for i in host.blocks}
        grouping = {i: group for i, group in grouping.items() if group}
        fit, bindings, gates, seconds = fit_bindings(host, port, layer_programs, grouping, calibration, protected, recovery)
        local, layer_local = energy(recovery, fit, probe)
        active_apply(recovery, fit, None)
        idle_loss, _ = text_nll(host, heldout)
        host.reset()
        if title == "qa":
            image, label, _ = dataset["optdigits_writer_pool"]
            task = reasoning(host, programs, port, image, label, vocab, recovery, fit, bindings)
        else:
            active_apply(recovery, fit, bindings)
            task = task_results(host, tasks, modes, vocab)
        installed_loss, _ = text_nll(host, heldout)
        host.verify_head()
        result = {"parent_parameter_count": identity["parameters"], "logical_slots": {str(i): len(plan[0]) for i, plan in fit.items()},
                  "text": pair_text(installed_loss, native, counts), "matched_muted_text": pair_text(idle_loss, native, counts),
                  "predicted_muted_ppl_ratio": math.exp(min(40, coefficient * local)),
                  "local_reconstruction_energy": layer_local, "gate_calibration": gates, "tasks": task,
                  "installation_prepare_seconds": seconds, "arm_wall_seconds": time.perf_counter() - tick}
        if title in ("joint80", "qa"):
            result["language"] = lexical_bench(host, language, baseline_language)
        if title == "joint80":
            result["latency"] = latency(host, withheld_text, next(iter(tasks["vision"].values()))[0])
            result["archived_overlay"] = save_joint_overlay(host, folder, port, vocab)
        write(path, result)
        results["installations"][title] = result
        print(name, title, "PPL ratio", result["text"]["ppl_ratio"], flush=True)
    verify_archive()
    write(folder / "results.json", results)


def read_json_safe(value):
    import json
    return json.loads(json.dumps(value, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    locked = PROTOCOL
    config = protocol()
    if args.stage == "plan":
        if locked.exists():
            raise FileExistsError(locked)
        verify_archive()
        if set(read(OUTPUT / "header_inventory.json")["checkpoints"]) != set(MODELS):
            raise AssertionError("Exact parameter counts must be verified before freezing this protocol")
        write(locked, config)
        print("Frozen replication protocol", digest(locked), flush=True)
        return
    if read(locked) != config:
        raise ValueError("Replication protocol inputs changed")
    if args.model is None:
        raise ValueError("Specify the one family to evaluate")
    execute(args.model, config)


if __name__ == "__main__":
    main()
