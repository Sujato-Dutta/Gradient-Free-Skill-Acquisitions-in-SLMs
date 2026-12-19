"""Summarize locked runs and independently check the structured OBS recurrence."""

import statistics

from inference import Experiment, torch
from capacity_repair import training_replay
from fixed_capacity import host_trace
from pilot import write
from preservation import covariance, ridge, sequence_batches
from validation import ROOT, TASKS, METHODS, read, verify_archive
from validation_data import scope_cohort


def ratio_interval(current, reference, groups=None):
    a, b = torch.tensor(current).double(), torch.tensor(reference).double()
    if groups is not None:
        keys = sorted(set(groups))
        group_rows = torch.tensor([[i for i, group in enumerate(groups) if group == key] for key in keys])
        a, b = a[group_rows].sum(dim=1), b[group_rows].sum(dim=1)
    draws = torch.randint(len(a), (6000, len(a)), generator=torch.Generator().manual_seed(48795))
    ratios = a[draws].sum(dim=1) / b[draws].sum(dim=1).clamp_min(1)
    return {"n": len(current), "correct": sum(current), "reference": sum(reference),
            "ratio": float(a.sum() / b.sum()), "ci95": torch.quantile(ratios, torch.tensor([0.025, 0.975], dtype=a.dtype)).tolist()}


def obs_check(activation, output_weight, planned):
    """Singleton structures in ZipLM Algorithm 1, recomputing the inverse from scratch."""
    center = activation - activation.mean(dim=0)
    hessian = ridge(covariance(center), 2e-3)
    active = torch.arange(output_weight.shape[1])
    current = output_weight.double().clone()
    found, predicted = [], []
    for _ in range(min(8, len(planned))):
        inverse = torch.linalg.inv(hessian)
        loss = current.square().sum(dim=0) / inverse.diagonal()
        removed = int(loss.argmin())
        found.append(int(active[removed]))
        predicted.append(float(loss[removed]))
        current = current - current[:, removed, None] @ (inverse[removed:removed + 1] / inverse[removed, removed])
        keep = torch.arange(len(active)) != removed
        hessian, current, active = hessian[keep][:, keep], current[:, keep], active[keep]
    return {"independent_structured_obs_prefix": found, "planned_prefix": planned[:len(found)],
            "same_slots": found == planned[:len(found)], "structured_obs_marginals": predicted}


@torch.inference_mode()
def main():
    verify_archive()
    anchors = read(ROOT / "native_and_frozen.json")
    plan = read(ROOT / "forecast.json")
    comparison = read(ROOT / "allocator_summary.json")
    groups = [row.group for row in scope_cohort()]
    errors, individual = [], {}
    for task in TASKS:
        results = {}
        for method in METHODS:
            data = read(ROOT / "arms" / f"{task}_{method}.json")
            item = {"text_ppl_ratio": data["text"]["ppl_ratio"], "text_ci95": data["text"]["paired_ci95"]}
            for key, value in data["scores"].items():
                if key == "scope":
                    item[key] = ratio_interval(value["correct"], anchors["frozen_tasks"][key]["correct"], groups)
                else:
                    item[key] = {name: ratio_interval(digits["correct"], anchors["frozen_tasks"][key][name]["correct"])
                                 for name, digits in value.items()}
            for layer in data["diagnostics"].values():
                observed, predicted = layer["heldout_actual_mse"], layer["predicted_calibration_mse"]
                errors.append(observed / predicted)
            results[method] = item
        individual[task] = results
    exp = Experiment()
    batches = sequence_batches(exp, training_replay())
    structured_obs = {}
    for layer in (3, 4, 5):
        activity, _, _ = host_trace(exp, batches, layer)
        weights = exp.model.gpt_neox.layers[layer].mlp.dense_4h_to_h.weight
        recorded = plan["arms"]["joint"]["joint"]["layers"][str(layer)]
        equivalent = obs_check(activity, weights, recorded["indices"])
        if not equivalent["same_slots"]:
            raise ArithmeticError("The structured OBS verification differs from the planned prefix")
        equivalent["max_marginal_difference"] = max(abs(x - y) for x, y in zip(
            equivalent["structured_obs_marginals"], recorded["marginals"]))
        structured_obs[str(layer)] = equivalent
    output = {"frozen_language": {key: {field: value[field] for field in ("vs_native", "accuracy", "n")} |
                                          {"native_accuracy": anchors["native_language"][key]["accuracy"]}
                                  for key, value in anchors["frozen_language"].items()},
              "native_vs_frozen_ppl": {key: anchors["text"][key] for key in ("ppl_ratio", "paired_ci95")},
              "arm_retention": individual,
              "matched_gate": {task: comparison["comparisons"][task]["conditional"]["ppl_ci97_5"][1] < 1 and
                               comparison["comparisons"][task]["conditional"][{"scope": "scope", "vision": "vision_primary"}[task]]["ci"][0] >= -0.03
                               for task in ("scope", "vision")},
              "local_mse_heldout_to_forecast": {"n": len(errors), "min": min(errors), "max": max(errors),
                                                "median": statistics.median(errors),
                                                "within_factor_two": sum(0.5 <= x <= 2 for x in errors)},
              "structured_obs": structured_obs}
    write(ROOT / "confirmation_metrics.json", output)
    print("Matched primary gate", output["matched_gate"], flush=True)
    print("Local MSE", output["local_mse_heldout_to_forecast"], flush=True)


if __name__ == "__main__":
    main()
