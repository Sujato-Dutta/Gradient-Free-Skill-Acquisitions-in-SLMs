"""Run a write-once forecast, then compare fixed programs and matched allocators."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from inference import CPU_IDS, AutoModelForCausalLM, Experiment, torch
from capacity_allocation import measured_joint_cost, select
from capacity_repair import training_replay
from fixed_capacity import bind_joint, host_trace
from geometric_vision import GeometricVision
from interference_data import scope_splits
from packed_scope import PackedScope
from pilot import write
from preservation import covariance, image_batches, ridge, sentence_losses, sequence_batches, text_result
from scope_circuit import carrier_basis
from scope_pilot import hash_file
from validation_data import HASHES, digit_cohorts, language_cohorts, scope_cohort, text_cohort, verify_data
from visual_pilot import load_digits, sample


ROOT = Path("results/validation")
PREVIOUS = Path("results/fixed_capacity")
METHODS = ("joint", "conditional", "activation", "magnitude")
TASKS = ("scope", "vision", "joint")
LOCKED_CODE = ("validation.py", "validation_data.py", "fixed_capacity.py", "capacity_allocation.py",
               "preservation.py", "packed_scope.py", "geometric_vision.py")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_archive():
    manifest = read(ROOT / "frozen_joint.json")
    for row in manifest["files"]:
        for key in ("source", "archive"):
            path = Path(manifest[key]) / row["name"]
            if hash_file(path) != row["sha256"]:
                raise ValueError(f"Frozen joint artifact changed: {path}")
    return Path(manifest["archive"])


def training_bundle(exp, basis):
    scope, vision = PackedScope(exp, basis), GeometricVision(exp, basis)
    amplitude, level, fold, emission = read(PREVIOUS / "folded.json")["selected"]["params"]
    spec = read(PREVIOUS / "design.json")["feature_only_selected"]["spec"]
    images, labels = load_digits("optdigits.tra")
    ids = torch.tensor(read(Path("results/vision/pilot.json"))["gallery_indices"])
    dev_ids = sample(labels, 9, 178913, torch.cat((ids, sample(labels, 5, 252, ids))))
    protect_ids = sample(labels, 8, 24812, torch.cat((ids, dev_ids)))
    protected_pixels = image_batches(vision.pack(images[protect_ids]))
    protected_scope = image_batches(scope.pack(scope_splits()["carrier"], amplitude))
    scoped = scope.folded_programs(level, fold, emission)
    visual = dict(zip((4, 5), vision.programs(images[ids], labels[ids], spec), strict=True))
    bundles = {
        "scope": {layer: [program | {"also_protect": protected_pixels}] for layer, program in scoped.items()},
        "vision": {layer: [program | {"also_protect": protected_scope}] for layer, program in visual.items()},
        "joint": {layer: [scoped[layer] | {"also_protect": protected_pixels}] +
                  ([visual[layer] | {"also_protect": protected_scope}] if layer in visual else [])
                  for layer in scoped},
    }
    return scope, vision, amplitude, spec, bundles


def estimate_reconstruction(activation, weights, selected, probe=None):
    keep = torch.ones(weights.shape[1], dtype=torch.bool)
    keep[selected] = False
    deleted = activation[:, selected] @ weights[:, selected].T
    observed = activation[:, keep]
    center = observed - observed.mean(dim=0)
    target = deleted - deleted.mean(dim=0)
    delta = torch.linalg.solve(ridge(covariance(center), 2e-3), center.T @ target / len(target))
    mean = deleted.mean(dim=0) - observed.mean(dim=0) @ delta
    tested = activation if probe is None else probe
    error = tested[:, selected] @ weights[:, selected].T - (tested[:, keep] @ delta + mean)
    return float(error.square().mean())


def rank(values):
    return torch.tensor([sum(x < v for x in values) + (sum(x == v for x in values) + 1) / 2 for v in values])


def paired_delta(a, b, groups=None, seed=10697, alpha=0.05):
    delta = torch.tensor(a).double() - torch.tensor(b).double()
    if groups is not None:
        keys = sorted(set(groups))
        delta = torch.stack([delta[torch.tensor([group == k for group in groups])].mean() for k in keys])
    indices = torch.randint(len(delta), (6000, len(delta)), generator=torch.Generator().manual_seed(seed))
    interval = torch.quantile(delta[indices].mean(dim=1), torch.tensor([alpha / 2, 1 - alpha / 2], dtype=delta.dtype))
    return {"delta": float(delta.mean()), "ci": interval.tolist(), "alpha": alpha}


def accuracies(exp, scope, vision, amplitude, rows, digits, arms):
    result = {}
    if "scope" in arms:
        r = scope.evaluate(rows, amplitude)
        expected = [scope.target_tokens[int(row.truth)] for row in rows]
        result["scope"] = {"open_tokens": r["open_tokens"], "correct": [p == y for p, y in zip(r["open_tokens"], expected)]}
    if "vision" in arms:
        result["vision"] = {}
        for name, (images, labels, _) in digits.items():
            r = vision.evaluate(images, labels)
            result["vision"][name] = {"predictions": r["predictions"],
                                      "correct": (torch.tensor(r["predictions"]) == labels).tolist(),
                                      "open_correct": (torch.tensor(r["open_tokens"]) == torch.tensor(vision.digit_ids)[labels]).tolist()}
    return result


def language(exp, encoded, base=None):
    result = {}
    for key, items in encoded.items():
        scores, _ = exp.score(items)
        correct = (scores > 0).tolist()
        record = {"accuracy": sum(correct) / len(correct), "correct": correct,
                  "mean_margin": float(scores.mean()), "n": len(correct)}
        if base is not None:
            record["vs_native"] = paired_delta(correct, base[key]["correct"])
        result[key] = record
    return result


def dose_schedule(activity, weights, count):
    result = []
    for size in (max(1, count // 2), count, min(activity.shape[1] - 1, 2 * count)):
        chosen, marginals = select(activity, weights, size)
        result.append({"count": size, "indices": chosen.tolist(), "regularized_cost": sum(marginals),
                       "reconstruction_mse": estimate_reconstruction(activity, weights, chosen)})
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    args = parser.parse_args()
    archive = verify_archive()
    verify_data()
    exp = Experiment()
    basis, _ = carrier_basis(exp)
    native = {name: tensor.clone() for name, tensor in exp.model.state_dict().items()}
    scope, vision, amplitude, spec, bundles = training_bundle(exp, basis)
    calibration = sequence_batches(exp, training_replay())
    activity = {layer: host_trace(exp, calibration, layer)[0] for layer in (3, 4, 5)}
    weights = {layer: exp.model.gpt_neox.layers[layer].mlp.dense_4h_to_h.weight.double() for layer in activity}
    plan_path = ROOT / "forecast.json"
    code = {name: hash_file(Path(name)) for name in LOCKED_CODE}
    text = text_cohort()
    rows = scope_cohort()
    digits = digit_cohorts()
    benchmarks = language_cohorts()
    cohort = {"text_sha256": hashlib.sha256("\n".join(text).encode()).hexdigest(),
              "scope_sha256": hashlib.sha256("\n".join(row.text() for row in rows).encode()).hexdigest(),
              "vision_ids": {key: values[-1].tolist() for key, values in digits.items()},
              "language_ids": {key: [row[-1] for row in values] for key, values in benchmarks.items()}}
    if args.stage == "plan":
        if plan_path.exists():
            raise FileExistsError("Refusing to replace the recorded pre-edit forecast")
        plan = {"stage": "before any capability edits or held-out inference", "utc": datetime.now(timezone.utc).isoformat(),
                "cpu_ids": CPU_IDS, "data_hashes": HASHES, "code_hashes": code, "cohorts": cohort,
                "scope_amp": amplitude, "vision_spec": spec, "arms": {},
                "tests": {"primary": "joint versus conditional within scope-only and vision-only",
                          "criterion": "upper 97.5% paired PPL ratio < 1 and lower paired accuracy delta >= -0.03",
                          "vision_primary": "equal weights over MNIST and USPS; fresh affine OptDigits is descriptive",
                          "accuracy_family": "Bonferroni across two task comparisons (97.5% paired intervals)",
                          "forecast": "within-task rank correlation of summed local ridge-MSE and text PPL, plus frozen local MSE forecasts",
                          "capacity": "mask existing output columns after budget-half/full/double reconstruction, measure local held-out MSE",
                          "retention": "95% relative installed accuracy and 105% host PPL relative to respective frozen baselines",
                          "language": "BLiMP and PIQA paired accuracy, 3-point noninferiority margin, descriptive raw log likelihood for PIQA"}}
        for task, bundle in bundles.items():
            plan["arms"][task] = {}
            for method in METHODS:
                results = {}
                for layer, programs in bundle.items():
                    n = sum(len(program["rows"]) for program in programs)
                    indices, marginal = select(activity[layer], weights[layer], n, method)
                    cost = measured_joint_cost(activity[layer], weights[layer], indices)
                    results[str(layer)] = {"indices": indices.tolist(), "count": n, "regularized_cost": cost,
                                           "reconstruction_mse": estimate_reconstruction(activity[layer], weights[layer], indices),
                                           "marginals": marginal}
                plan["arms"][task][method] = {"layers": results,
                                              "total_predicted_local_mse": sum(row["reconstruction_mse"] for row in results.values())}
        plan["dose"] = {str(layer): dose_schedule(activity[layer], weights[layer],
                                                 plan["arms"]["joint"]["joint"]["layers"][str(layer)]["count"])
                        for layer in (3, 4, 5)}
        write(plan_path, plan)
        print("Frozen pre-edit forecast", hash_file(plan_path), flush=True)
        return

    plan = read(plan_path)
    if code != plan["code_hashes"] or cohort != plan["cohorts"]:
        raise ValueError("Protocol code or cohorts differ from the plan")
    encoded = {name: exp.encode(pairs, sentences=True) for name, pairs in benchmarks.items()}
    ground = sentence_losses(exp, text)
    original_language = language(exp, encoded)
    fresh_batches = sequence_batches(exp, text)
    fresh = {layer: host_trace(exp, fresh_batches, layer) for layer in activity}
    dose = {}
    for layer in activity:
        records = []
        for row in plan["dose"][str(layer)]:
            indices = torch.tensor(row["indices"])
            value = estimate_reconstruction(activity[layer], weights[layer], indices, probe=fresh[layer][0])
            records.append(row | {"heldout_mse": value})
        dose[str(layer)] = records
    baseline_path = ROOT / "native_and_frozen.json"
    exp.model = AutoModelForCausalLM.from_pretrained(archive, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="eager").eval().requires_grad_(False)
    anchor = accuracies(exp, scope, vision, amplitude, rows, digits, ("scope", "vision"))
    write(baseline_path, {"text": text_result(sentence_losses(exp, text), ground),
                          "native_language": original_language, "frozen_language": language(exp, encoded, original_language),
                          "frozen_tasks": anchor, "dose": dose})
    print("Frozen checkpoint evaluated", flush=True)
    all_results = {}
    for task, bundle in bundles.items():
        all_results[task] = {}
        for method in METHODS:
            path = ROOT / "arms" / f"{task}_{method}.json"
            if path.exists():
                previous = read(path)
                if previous["forecast"] != hash_file(plan_path):
                    raise ValueError(f"Arms from another forecast at {path}")
                all_results[task][method] = previous
                continue
            exp.model.load_state_dict(native)
            diagnostics = {}
            for layer, programs in bundle.items():
                predicted = plan["arms"][task][method]["layers"][str(layer)]
                indices = torch.tensor(predicted["indices"])
                bind = bind_joint(exp, layer, programs, calibration, method=method, planned_slots=indices,
                                  host_activity=activity[layer])
                acts, _, pre = fresh[layer]
                edited_mlp = exp.model.gpt_neox.layers[layer].mlp
                held_mse = estimate_reconstruction(activity[layer], weights[layer], indices, probe=acts)
                original_bias = native[f"gpt_neox.layers.{layer}.mlp.dense_4h_to_h.bias"].double()
                local_preds = edited_mlp(pre.float()).double()
                original_out = acts @ weights[layer].T + original_bias
                actual_mse = float((local_preds - original_out).square().mean())
                diagnostics[str(layer)] = {"predicted_calibration_mse": predicted["reconstruction_mse"],
                                           "counterfactual_without_gate_mse": held_mse,
                                           "heldout_actual_mse": actual_mse, "binding": bind}
            result = {"forecast": hash_file(plan_path), "task": task, "method": method, "diagnostics": diagnostics,
                      "text": text_result(sentence_losses(exp, text), ground),
                      "scores": accuracies(exp, scope, vision, amplitude, rows, digits,
                                           ("scope", "vision") if task == "joint" else (task,))}
            write(path, result)
            all_results[task][method] = result
            print(task, method, "text PPL ratio", result["text"]["ppl_ratio"], flush=True)
    comparisons = {}
    for task, runs in all_results.items():
        predictions = [plan["arms"][task][method]["total_predicted_local_mse"] for method in METHODS]
        observations = [sum(z["heldout_actual_mse"] for z in runs[method]["diagnostics"].values()) for method in METHODS]
        ratios = [runs[method]["text"]["ppl_ratio"] for method in METHODS]
        compare = {"order": METHODS, "predicted_local_mse": predictions, "heldout_local_mse": observations,
                   "observed_ppl_ratios": ratios, "rank_local": float(torch.corrcoef(torch.stack((rank(predictions), rank(observations))))[0, 1]),
                   "rank_ppl": float(torch.corrcoef(torch.stack((rank(predictions), rank(ratios))))[0, 1])}
        for method in METHODS[1:]:
            a, b = runs["joint"], runs[method]
            left = torch.tensor(a["text"]["sentence_nll_sum"], dtype=torch.float64)
            right = torch.tensor(b["text"]["sentence_nll_sum"], dtype=torch.float64)
            counts = torch.tensor(a["text"]["sentence_tokens"])
            delta = left - right
            draws = torch.randint(len(delta), (6000, len(delta)), generator=torch.Generator().manual_seed(11403))
            q = torch.quantile((delta[draws].sum(dim=1) / counts[draws].sum(dim=1)).exp(),
                               torch.tensor([0.0125, 0.9875], dtype=delta.dtype))
            tests = {"ppl_ratio": float((delta.sum() / counts.sum()).exp()), "ppl_ci97_5": q.tolist()}
            if task in ("scope", "joint"):
                tests["scope"] = paired_delta(a["scores"]["scope"]["correct"], b["scores"]["scope"]["correct"],
                                              groups=[row.group for row in rows], alpha=0.025)
            if task in ("vision", "joint"):
                for key in digits:
                    tests[key] = paired_delta(a["scores"]["vision"][key]["correct"], b["scores"]["vision"][key]["correct"],
                                              alpha=0.025)
                a_pool, b_pool = ([item for key in ("mnist", "usps") for item in result["scores"]["vision"][key]["correct"]]
                                  for result in (a, b))
                tests["vision_primary"] = paired_delta(a_pool, b_pool, alpha=0.025)
            compare[method] = tests
        comparisons[task] = compare
    verify_archive()
    write(ROOT / "allocator_summary.json", {"forecast": hash_file(plan_path), "comparisons": comparisons, "dose": dose})


if __name__ == "__main__":
    main()
