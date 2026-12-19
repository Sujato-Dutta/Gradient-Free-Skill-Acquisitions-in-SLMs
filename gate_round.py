"""One CPU round of payload-aware allocation and pre-edit nonlinear forecasting."""

import argparse
import hashlib
import math
import os
import random
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from inference import CPU_IDS, Experiment, torch
from capacity_allocation import select
from capacity_pilot import mnist
from capacity_repair import training_replay
from pilot import write
from preservation import covariance, ridge, sequence_batches
from scope_circuit import carrier_basis
from scope_data import Query
from scope_pilot import hash_file
from validation import read, training_bundle, verify_archive
from validation_data import DATA, mnist_source, reduced, text_cohort
from validation_extensions import DotProduct, open_tokens
from validation_tangent import transform
from visual_pilot import load_digits, sample


ROOT = Path("results/gate_round")
TASKS = ("vision", "scope", "dot")
CONTROLS = ("zip", "singleton")
PROPOSALS = (0.5, 0.85)
GATE_WIDTH = 0.20


def one_core():
    cpu = CPU_IDS[0]
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << cpu):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, {cpu})
    torch.set_num_threads(1)
    return [cpu]


def checkpoint_inventory():
    manifests = {}
    for weight in sorted(Path("results").rglob("model.safetensors")):
        if ROOT not in weight.parents:
            for file in sorted(weight.parent.iterdir()):
                if file.is_file():
                    manifests[file.as_posix()] = hash_file(file)
    verify_archive()
    return manifests


def cohorts():
    lines = (DATA / "en_ewt-ud-dev.conllu").read_text(encoding="utf-8").splitlines()
    old = set(text_cohort())
    sentences = sorted({line[9:] for line in lines if line.startswith("# text = ") and 20 < len(line) < 340} - old)
    chosen = random.Random(483920).sample(sentences, 360)
    return chosen[:140], chosen[140:]


def native_traces(exp, batches):
    activations, norms, scales = ({layer: [] for layer in (3, 4, 5)} for _ in range(3))
    hooks = []
    mask = None

    def capture(collection, layer, extract):
        def hook(_module, inputs):
            collection[layer].append(extract(inputs[0][mask]).double())
        return hook

    for layer in (3, 4, 5):
        block = exp.model.gpt_neox.layers[layer]
        hooks += [
            block.mlp.dense_4h_to_h.register_forward_pre_hook(capture(activations, layer, lambda x: x)),
            block.mlp.dense_h_to_4h.register_forward_pre_hook(capture(norms, layer, lambda x: x)),
            block.post_attention_layernorm.register_forward_pre_hook(
                capture(scales, layer, lambda x: (x.var(dim=-1, unbiased=False) + 1e-5).sqrt())),
        ]
    try:
        for kwargs, mask in batches:
            exp.model.gpt_neox(**kwargs, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return tuple({layer: torch.cat(rows) for layer, rows in store.items()} for store in (activations, norms, scales))


def fixed_programs(exp, basis):
    scope, vision, amplitude, _, bundles = training_bundle(exp, basis)
    dot = DotProduct(vision, scope, basis)
    typed = {
        task: {layer: group[0] for layer, group in bundles[task].items()}
        for task in ("scope", "vision")
    }
    typed["dot"] = dot.programs(0.5)
    typed["dot"][5]["writes"] = 4 * typed["dot"][5]["writes"]
    joint = read(Path("results/fixed_capacity/folded_wide.json"))["selected"]["geometry"]
    numeric = read(Path("results/validation/dot_extension.json"))["arms"]["0.5"]["binding"]
    programs = {}
    for task, layers in typed.items():
        programs[task] = {}
        for layer, program in layers.items():
            if task == "dot":
                evidence = numeric[str(layer)]["programs"][0]
            else:
                evidence = joint[str(layer)]["programs"][int(task == "vision")]
            programs[task][layer] = program | {key: evidence[key] for key in ("mode_gain", "expected_marker")}
    return (scope, vision, dot, amplitude), programs


def gate_geometry(exp, layer, program):
    norm = exp.model.gpt_neox.layers[layer].post_attention_layernorm
    u = program["rows"] + program["mode_gain"] * program["marker"]
    b = program["thresholds"] - program["mode_gain"] * program["expected_marker"]
    affine = u / norm.weight.double()
    bias = b - affine @ norm.bias.double()
    sharp = program.get("sharpness", 20)
    return u, affine, bias, sharp, program["writes"]


def gate_candidate(exp, layer, programs, train, screen, precision, weights, beta):
    """Rank whole masks by local innovation and a signed gate-crossing surrogate."""
    trained = train[0][layer]
    activity, norms, scales = screen
    full_weights = weights[layer]
    diagonal = precision.diagonal()
    innovation = ((activity[layer] - trained.mean(dim=0)) @ precision) / diagonal
    local = full_weights.square().sum(dim=0) / diagonal
    count = len(programs[layer]["rows"])
    shortlist = local.argsort(stable=True)[:min(3 * count, len(local))]
    u, affine, bias, sharp, writes = gate_geometry(exp, layer, programs[layer])
    margin = norms[layer] @ affine.T + bias
    gated_write = (torch.nn.functional.gelu(margin * sharp) / sharp) @ writes
    # Signed cancellation between an existing leak and the marginal slot-induced residual.
    # Normalize by leak magnitude per token so a single very large write cannot set the ranking.
    direction = gated_write / gated_write.norm(dim=1, keepdim=True).clamp_min(1.0)
    cancellation = -(innovation[:, shortlist] * (direction @ full_weights[:, shortlist])).mean(dim=0)
    crossing = torch.zeros_like(cancellation)
    if layer + 1 in programs:
        later = layer + 1
        u, affine, bias, _, _ = gate_geometry(exp, later, programs[later])
        gate, index = (norms[later] @ affine.T + bias).max(dim=1)
        ln = exp.model.gpt_neox.layers[later].post_attention_layernorm
        normalized = (norms[later] - ln.bias.double()) / ln.weight.double()
        normal = u[index] - u[index].mean(dim=1, keepdim=True)
        normal -= normalized * (normalized * normal).mean(dim=1, keepdim=True)
        normal /= scales[later][:, None]
        displacement = -innovation[:, shortlist] * (normal @ full_weights[:, shortlist])
        # Smoothed zero-threshold exceedance change, with a straight residual transport proposal.
        new = torch.nn.functional.softplus((gate[:, None] + displacement) / GATE_WIDTH)
        old = torch.nn.functional.softplus(gate / GATE_WIDTH)
        crossing = (new - old[:, None]).mean(dim=0)
    def standardize(value):
        return (value - value.mean()) / value.std(unbiased=False).clamp_min(1e-9)
    score = ((1 - beta) * standardize(local[shortlist].log()) +
             beta * (standardize(cancellation) + standardize(crossing)))
    chosen = shortlist[score.argsort(stable=True)[:count]]
    return chosen


def compile_shadow(exp, scope, slots, calibration):
    """Construct virtual parameter tensors without assigning them to a live module."""
    shadow = {}
    for layer, program in scope.items():
        block = exp.model.gpt_neox.layers[layer]
        entry, out = block.mlp.dense_h_to_4h, block.mlp.dense_4h_to_h
        index = torch.as_tensor(slots[layer], dtype=torch.long)
        mask = torch.ones(out.weight.shape[1], dtype=torch.bool)
        mask[index] = False
        activity = calibration[layer]
        target = activity[:, index] @ out.weight[:, index].double().T
        survivors = activity[:, mask]
        x = survivors - survivors.mean(dim=0)
        y = target - target.mean(dim=0)
        compensation = torch.linalg.solve(ridge(covariance(x), 2e-3), x.T @ y / len(x))
        _, affine, bias, sharp, writes = gate_geometry(exp, layer, program)
        first, first_bias = entry.weight.clone(), entry.bias.clone()
        last, last_bias = out.weight.clone(), out.bias.clone()
        first[index], first_bias[index] = (sharp * affine).float(), (sharp * bias).float()
        last[:, index] = (writes.T / sharp).float()
        last[:, mask] = (out.weight[:, mask].double() + compensation.T).float()
        last_bias += target.mean(dim=0) - survivors.mean(dim=0) @ compensation
        shadow[layer] = (first, first_bias, last, last_bias, index)
    return shadow


@contextmanager
def replay(exp, shadow):
    """Temporary full-network forward intervention, with the live parameters unchanged."""
    def replace(tensors):
        def run(module, inputs, _output):
            first, first_bias, last, last_bias, _ = tensors
            state = torch.nn.functional.linear(inputs[0], first, first_bias)
            return torch.nn.functional.linear(module.act(state), last, last_bias)
        return run

    handles = [exp.model.gpt_neox.layers[layer].mlp.register_forward_hook(replace(tensors))
               for layer, tensors in shadow.items()]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def no_writes(shadow):
    knockout = {}
    for layer, (first, fbias, last, lbias, slots) in shadow.items():
        muted = last.clone()
        muted[:, slots] = 0
        knockout[layer] = (first, fbias, muted, lbias, slots)
    return knockout


def text_losses(exp, encoded, shadow=None, actual_slots=None):
    """Next-token loss plus the fraction of scored tokens with a positive inserted preactivation."""
    totals, counts, gates = [], [], {}
    active = None
    handles = []
    tracked = shadow if shadow is not None else actual_slots or {}

    def gate_hook(layer, index):
        def capture(module, inputs, output):
            if shadow is None:
                margin = output[active][:, index]
            else:
                first, first_bias, _, _, _ = shadow[layer]
                margin = torch.nn.functional.linear(inputs[0][active], first[index], first_bias[index])
            gates.setdefault(str(layer), []).append(int((margin > 0).any(dim=1).sum()))
        return capture

    for layer, weights in tracked.items():
        index = weights[-1] if shadow is not None else weights
        entry = exp.model.gpt_neox.layers[layer].mlp.dense_h_to_4h
        handles.append(entry.register_forward_hook(gate_hook(layer, index)))
    try:
        with replay(exp, {} if shadow is None else shadow):
            for start in range(0, len(encoded), 16):
                ids = [(0, *row) for row in encoded[start:start + 16]]
                tokens = exp.padded(ids)
                lengths = torch.tensor([len(row) - 1 for row in ids])
                active = torch.arange(tokens.shape[1])[None] < lengths[:, None]
                states = exp.forward(tokens).last_hidden_state
                batch, pos = active.nonzero(as_tuple=True)
                loss = torch.zeros(len(ids), dtype=torch.float64)
                for base in range(0, len(batch), 128):
                    part = slice(base, base + 128)
                    logits = exp.model.embed_out(states[batch[part], pos[part]])
                    nll = torch.nn.functional.cross_entropy(logits, tokens[batch[part], pos[part] + 1], reduction="none")
                    loss.index_add_(0, batch[part], nll.double())
                totals.extend(loss.tolist())
                counts.extend(lengths.tolist())
    finally:
        for handle in handles:
            handle.remove()
    return {"nll": totals, "tokens": counts, "gate_positive": {key: sum(values) for key, values in gates.items()}}


def metrics(result, native, muted):
    tokens = sum(result["tokens"])
    nll, zero, original = (sum(row["nll"]) for row in (result, muted, native))
    risks = torch.tensor([(a - b) / n for a, b, n in zip(result["nll"], muted["nll"], result["tokens"], strict=True)])
    tail = risks.relu().topk(math.ceil(len(risks) / 10)).values.mean().item()
    return {"ppl_ratio": math.exp((nll - original) / tokens), "gate_effect_nats": (nll - zero) / tokens,
            "gate_positive_rate": {layer: count / tokens for layer, count in result["gate_positive"].items()},
            "gate_tail_nats": tail, "risk_score": (nll - original) / tokens + tail}


def modal_inputs(task, interfaces, screen):
    scope, vision, dot, amplitude = interfaces
    if task == "dot":
        rng = torch.Generator().manual_seed(190605 if screen else 190607)
        operands = 2 * torch.rand((160 if screen else 420, 6), generator=rng, dtype=torch.float64) - 1
        expected = ((operands[:, :3] * operands[:, 3:]).sum(dim=1) > 0).long()
        return dot.pack(operands), torch.tensor(scope.target_tokens)[expected]
    if task == "vision":
        if screen:
            images, labels = load_digits("optdigits.tra")
            gallery = torch.tensor(read(Path("results/vision/pilot.json"))["gallery_indices"])
            ids = sample(labels, 12, 41136, gallery)
            images, labels = images[ids], labels[ids]
        else:
            images, labels = load_digits("optdigits.tes")
            ids = sample(labels, 32, 41138)
            images, labels = transform(images[ids], x=-0.12, y=0.08, scale=1.07), labels[ids]
            raster, digits = mnist_source()
            excluded = [mnist(40)[2], torch.tensor(read(Path("results/validation/forecast.json"))["cohorts"]["vision_ids"]["mnist"]),
                        torch.tensor(read(Path("results/validation/tangent_forecast.json"))["holdout"]["mnist_new"]),
                        torch.tensor(read(Path("results/validation/predicate_followup.json"))["image_ids"])]
            fresh = sample(digits, 10, 67719, torch.cat(excluded))
            images, labels = torch.cat((images, reduced(raster[fresh]))), torch.cat((labels, digits[fresh]))
        return vision.pack(images), torch.tensor(vision.digit_ids)[labels]
    rows = []
    rng = random.Random(91840 if screen else 91841)
    for frame in range(12 if screen else 32):
        number = 870 + frame if screen else 1020 + frame
        depth_set = rng.sample(range(9), 6)
        for depth in depth_set:
            for false in (0, 1):
                outside = f"Packet {number} labels the unrelated clause " + "not " * (frame % 3) + "False."
                inside = ("not " if frame % 2 else "It is not the case that ") * depth + ("False" if false else "True")
                rows.append(Query(outside, inside, (depth + false) % 2 == 0, str(number), depth, frame % 3, false))
    expected = torch.tensor(scope.target_tokens)[torch.tensor([int(row.truth) for row in rows])]
    return scope.pack(rows, amplitude), expected


def modal_score(exp, indexed, shadow=None):
    embedded, labels = indexed
    with replay(exp, {} if shadow is None else shadow):
        tokens, _ = open_tokens(exp, embedded)
    return (tokens == labels).tolist()


def load_compiled(exp, shadow):
    for layer, (first, first_bias, last, last_bias, _) in shadow.items():
        mlp = exp.model.gpt_neox.layers[layer].mlp
        for param, value in ((mlp.dense_h_to_4h.weight, first), (mlp.dense_h_to_4h.bias, first_bias),
                             (mlp.dense_4h_to_h.weight, last), (mlp.dense_4h_to_h.bias, last_bias)):
            param.copy_(value)


def paired_ppl(current, baseline, alpha=0.05):
    tokens = torch.tensor(current["tokens"], dtype=torch.float64)
    diff = torch.tensor(current["nll"], dtype=torch.float64) - torch.tensor(baseline["nll"], dtype=torch.float64)
    draw = torch.randint(len(diff), (4000, len(diff)), generator=torch.Generator().manual_seed(70856))
    draw_ratio = (diff[draw].sum(dim=1) / tokens[draw].sum(dim=1)).exp()
    interval = torch.quantile(draw_ratio, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
    return {"ratio": float((diff.sum() / tokens.sum()).exp()), "ci": interval}


def paired_retention(current, baseline, clustered=False):
    a, b = (torch.tensor(sequence, dtype=torch.float64) for sequence in (current, baseline))
    if clustered:
        a, b = [row.reshape(-1, 12).sum(dim=1) for row in (a, b)]
    draw = torch.randint(len(a), (4000, len(a)), generator=torch.Generator().manual_seed(51809))
    ratios = a[draw].sum(dim=1) / b[draw].sum(dim=1).clamp_min(1)
    interval = torch.quantile(ratios, torch.tensor([0.025, 0.975], dtype=a.dtype)).tolist()
    return {"ratio": float(a.sum() / b.sum().clamp_min(1)), "ci": interval}


def save_checkpoint(exp, task, arm, interfaces):
    destination = ROOT / "checkpoints" / f"{task}_{arm}"
    if destination.exists():
        raise FileExistsError(destination)
    exp.model.save_pretrained(destination)
    exp.tokenizer.save_pretrained(destination)
    archived = verify_archive()
    if task in ("scope", "vision"):
        file = "packed_scope_layout.json" if task == "scope" else "raw_pixel_layout.json"
        shutil.copyfile(archived / file, destination / file)
    else:
        dot = interfaces[2]
        write(destination / "numeric_layout.json", {"coordinates": dot.coords.tolist(), "witness": dot.witness.tolist(),
              "mode": dot.mode.tolist(), "amplitude": 4096, "answer_tokens": dot.scope.target_tokens})
    files = {}
    for file in sorted(destination.iterdir()):
        file.chmod(0o444)
        files[file.name] = hash_file(file)
    return {"path": destination.as_posix(), "files": files}


def prepare_plan():
    screen, holdout = cohorts()
    return {"code": hash_file(Path(__file__)), "core_ids": one_core(),
            "source_sha256": hash_file(Path("assets/model/model.safetensors")),
            "screen_sha256": hashlib.sha256("\n".join(screen).encode()).hexdigest(),
            "holdout_sha256": hashlib.sha256("\n".join(holdout).encode()).hexdigest(),
            "candidates": list(PROPOSALS), "controls": list(CONTROLS), "n_screen_text": len(screen),
            "n_holdout_text": len(holdout), "compensation": "matched native centered surviving-neuron ridge",
            "gate": "from earlier installed checkpoints and reports, held fixed for every arm per capability",
            "acceptance": "Best candidate on screen risk among two proposals with at most 3pp below best control screen task accuracy; otherwise lowest risk and flag.",
            "primary": "Upper Bonferroni paired confidence bound on host PPL ratio versus each control < 1 and lower paired retention bound >= 0.95.",
            "visual_holdout": "320 new affine OptDigits inputs from reused sources and 100 MNIST images disjoint from past test samples.",
            "scope_holdout": "384 new carrier/depth examples; dot holdout 420 fresh uniform operand pairs."}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    args = parser.parse_args()
    protocol = ROOT / "protocol.json"
    source_inventory = ROOT / "preserved_checkpoints.json"
    forecast_path = ROOT / "pre_edit_forecast.json"
    config = prepare_plan()
    if args.stage == "plan":
        if protocol.exists() or source_inventory.exists():
            raise FileExistsError("Refusing to overwrite the locked round")
        write(source_inventory, checkpoint_inventory())
        write(protocol, config)
        print("Frozen protocol", hash_file(protocol), flush=True)
        return
    if read(protocol) != config or read(source_inventory) != checkpoint_inventory():
        raise ValueError("Frozen round inputs or checkpoint bytes changed")
    if forecast_path.exists():
        raise FileExistsError("One experimental round has already recorded its forecast")
    exp = Experiment()
    weights_before = {name: value.clone() for name, value in exp.model.state_dict().items()}
    basis, _ = carrier_basis(exp)
    interfaces, programs = fixed_programs(exp, basis)
    calibration = native_traces(exp, sequence_batches(exp, training_replay()[:220]))
    screen_text, held_text = cohorts()
    screen_traces = native_traces(exp, sequence_batches(exp, screen_text))
    encoded_screen = exp.tokenizer(screen_text, add_special_tokens=False).input_ids
    native_screen = text_losses(exp, encoded_screen)
    weights = {layer: exp.model.gpt_neox.layers[layer].mlp.dense_4h_to_h.weight.double() for layer in (3, 4, 5)}
    precision = {layer: torch.linalg.inv(ridge(covariance(z - z.mean(dim=0)), 2e-3))
                 for layer, z in calibration[0].items()}
    forecast = {"protocol": hash_file(protocol), "before_any_live_weight_edits": True, "tasks": {}}
    arms = {}
    for task in TASKS:
        choices = {}
        for label, original in zip(CONTROLS, ("joint", "conditional"), strict=True):
            choices[label] = {layer: select(calibration[0][layer], weights[layer], len(p["rows"]), method=original)[0]
                              for layer, p in programs[task].items()}
        for beta in PROPOSALS:
            choices[str(beta)] = {layer: gate_candidate(exp, layer, programs[task], calibration, screen_traces,
                                                        precision[layer], weights, beta) for layer in programs[task]}
        predicted = {}
        screen_inputs = modal_inputs(task, interfaces, True)
        for arm, slots in choices.items():
            shadow = compile_shadow(exp, programs[task], slots, calibration[0])
            visible = text_losses(exp, encoded_screen, shadow=shadow)
            hidden = text_losses(exp, encoded_screen, shadow=no_writes(shadow))
            accuracy = sum(modal_score(exp, screen_inputs, shadow)) / len(screen_inputs[-1])
            predicted[arm] = metrics(visible, native_screen, hidden) | {"accuracy": accuracy,
                              "slots": {layer: ids.tolist() for layer, ids in slots.items()}}
        best = max(predicted[key]["accuracy"] for key in CONTROLS)
        candidates = [key for key in map(str, PROPOSALS) if predicted[key]["accuracy"] >= best - 0.03]
        selected = min(candidates or list(map(str, PROPOSALS)), key=lambda key: predicted[key]["risk_score"])
        forecast["tasks"][task] = {"arms": predicted, "selected": selected, "passed_screen_accuracy": bool(candidates)}
        arms[task] = {label: choices[label] for label in CONTROLS} | {"gate": choices[selected]}
        print(task, "screen winner", selected, "predicted PPL", {k: round(v["ppl_ratio"], 5) for k, v in predicted.items()}, flush=True)
    if any(not torch.equal(value, weights_before[key]) for key, value in exp.model.state_dict().items()):
        raise ArithmeticError("A pre-edit predictor changed live parameters")
    forecast["utc"] = datetime.now(timezone.utc).isoformat()
    write(forecast_path, forecast)
    forecast_path.chmod(0o444)
    print("Pre-edit forecast recorded", hash_file(forecast_path), flush=True)
    encoded_heldout = exp.tokenizer(held_text, add_special_tokens=False).input_ids
    native_heldout = text_losses(exp, encoded_heldout)
    combined = {}
    for task in TASKS:
        outcomes = {}
        held_inputs = modal_inputs(task, interfaces, False)
        for arm, slots in arms[task].items():
            exp.model.load_state_dict(weights_before)
            shadow = compile_shadow(exp, programs[task], slots, calibration[0])
            # Same-input replay is a separate numerical check on screen inputs only.
            snippet = exp.padded(encoded_screen[:4])
            with replay(exp, shadow):
                reference = exp.forward(snippet).last_hidden_state
            load_compiled(exp, shadow)
            error = float((exp.forward(snippet).last_hidden_state - reference).abs().max())
            if error > 1e-5:
                raise ArithmeticError(f"Virtual and materialized parameters diverged: {error}")
            visible = text_losses(exp, encoded_heldout, actual_slots=slots)
            hidden = text_losses(exp, encoded_heldout, shadow=no_writes(shadow))
            installed = modal_score(exp, held_inputs)
            outcomes[arm] = {"metrics": metrics(visible, native_heldout, hidden),
                             "host_interval": paired_ppl(visible, native_heldout),
                             "heldout": visible, "counterfactual_muted": hidden,
                             "correct": installed, "same_input_max_hidden_error": error}
            if arm == "zip":
                reference_correct = sum(installed)
            if sum(installed) >= 0.95 * reference_correct and outcomes[arm]["host_interval"]["ci"][1] <= 1.05:
                if not torch.equal(exp.model.embed_out.weight, weights_before["embed_out.weight"]):
                    raise ArithmeticError("Vocabulary projection changed")
                outcomes[arm]["checkpoint"] = save_checkpoint(exp, task, arm, interfaces)
            print(task, arm, outcomes[arm]["metrics"]["ppl_ratio"], sum(installed), "/", len(installed), flush=True)
        predicted = forecast["tasks"][task]
        comparisons = {}
        for arm in CONTROLS:
            a, b = outcomes["gate"], outcomes[arm]
            ci = paired_ppl(a["heldout"], b["heldout"], alpha=0.05 / 6)
            retention = paired_retention(a["correct"], b["correct"], clustered=task == "scope")
            estimate = predicted["arms"][predicted["selected"]]["ppl_ratio"] / predicted["arms"][arm]["ppl_ratio"]
            comparisons[arm] = {"observed": ci, "predicted_ratio": estimate, "task_retention": retention,
                                "superiority": ci["ci"][1] < 1 and retention["ci"][0] >= 0.95}
        combined[task] = {"outcomes": outcomes, "comparisons": comparisons}
        write(ROOT / f"{task}.json", combined[task])
    if read(source_inventory) != checkpoint_inventory():
        raise ValueError("An existing checkpoint changed")
    write(ROOT / "results.json", {"forecast_sha256": hash_file(forecast_path), "tasks": combined})


if __name__ == "__main__":
    main()
