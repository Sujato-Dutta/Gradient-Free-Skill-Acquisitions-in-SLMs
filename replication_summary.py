"""Summarize the locked replication without additional model inference."""

import csv
import json
import math
from pathlib import Path


ROOT = Path("results/replication")
MODELS = ("pythia", "babyllama", "datadecide", "gpt2")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean_absolute(records, key):
    if not records:
        return None
    return sum(abs(item[key] - item["observed"]) for item in records) / len(records)


def classify(points):
    definite = [entry for entry in points if entry["ci95"][1] <= 1.05]
    fail = [entry for entry in points if entry["ci95"][0] > 1.05]
    return {"largest_tested_dose_with_upper_bound_at_most_5_percent": definite[-1] if definite else None,
            "first_tested_dose_with_lower_bound_above_5_percent": fail[0] if fail else None}


def condensed(task):
    return {name: {metric: row[metric]["correct"] for metric in ("greedy", "choice")} |
                  {"n": row["greedy"]["n"]} for name, row in task.items()}


def relative_accuracy(edited, reference):
    numerator = edited["greedy"]["correct"]
    denominator = reference["greedy"]["correct"]
    return numerator / denominator if denominator else None


def summarize():
    models, forecast_errors, anchored_errors = {}, [], []
    for name in MODELS:
        folder = ROOT / name
        path = folder / "results.json"
        if not path.exists():
            continue
        result = load(path)
        forecast = load(folder / "forecast.json")
        anchor_path = folder / "single_dose_forecast.json"
        anchor = load(anchor_path) if anchor_path.exists() else None
        points = []
        for dose, measured in result["host_only_curve"].items():
            prior = forecast["curve"][dose]
            points.append({"dose": float(dose), "total_slots": sum(prior["counts"].values()),
                           "ppl_ratio": measured["ppl_ratio"], "ci95": measured["ci95"],
                           "forecast_ratio": prior["predicted_ppl_ratio"], "width_baseline_ratio": prior["width_only_ppl_ratio"]})
            if name != "pythia":
                errors = {"model": name, "dose": dose, "observed": measured["nll_delta"],
                          "calibration_energy": math.log(prior["predicted_ppl_ratio"]),
                          "width_only": math.log(prior["width_only_ppl_ratio"]), "unchanged": 0.0}
                forecast_errors.append(errors)
                if anchor and float(dose) > anchor["anchor"]:
                    anchored_errors.append(errors | {"host_anchor": math.log(anchor["predict_ppl_ratio"][dose])})
        arms = {}
        for arm, payload in result["installations"].items():
            tasks = payload["tasks"]
            if arm == "qa":
                scores = {"paired_questions": {key: tasks[key]["greedy"]["correct"]
                          for key in ("native", "installed", "shuffled_images", "vote_writer_knockout")},
                          "paired_choices": {key: tasks[key]["choice"]["correct"]
                          for key in ("native", "installed", "shuffled_images", "vote_writer_knockout")},
                          "n": tasks["n"], "cue_hits": tasks["typed_reference_probe"],
                          "shuffled_comparison": tasks["greedy_shuffled_delta"]}
            else:
                scores = {mode: condensed(cohorts) for mode, cohorts in tasks.items()}
            arms[arm] = {"objective": scores, "slots": payload["logical_slots"], "text_ppl_ratio": payload["text"]["ppl_ratio"],
                         "text_ci95": payload["text"]["ci95"], "matched_muted_ppl_ratio": payload["matched_muted_text"]["ppl_ratio"],
                         "active_over_muted_ppl_ratio": payload["text"]["ppl_ratio"] / payload["matched_muted_text"]["ppl_ratio"],
                         "predicted_muted_ppl_ratio": payload["predicted_muted_ppl_ratio"],
                         "installation_prepare_seconds": payload["installation_prepare_seconds"],
                         "full_arm_seconds": payload["arm_wall_seconds"]}
            if arm == "joint80":
                arms[arm]["archived_overlay"] = payload["archived_overlay"]
                arms[arm]["paired_language"] = {
                    benchmark: {"native": result["native_language"][benchmark]["correct"],
                                "joint": item["correct"], "n": item["n"], "change": item["paired"]}
                    for benchmark, item in payload["language"].items()}
                arms[arm]["relative_latency"] = {
                    mode: metric["median_seconds"] / result["native_latency"][mode]["median_seconds"]
                    for mode, metric in payload["latency"].items()}
                arms[arm]["same_host_isolated_greedy_retention"] = {
                    mode: {dataset: relative_accuracy(actual, result["installations"][mode]["tasks"][mode][dataset])
                           for dataset, actual in section.items()} for mode, section in tasks.items()}
        models[name] = {"count": forecast["model"]["parameters"], "pretrained_geometry": forecast["pretrained_properties"],
                        "host_only_curve": points, "host_only_capacity": classify(points), "arms": arms,
                        "native_ppl": result["native_text_ppl"], "native_task_scores": result["native_task_scores"],
                        "setup_wall_seconds": result["setup_wall_seconds"], "native_latency": result["native_latency"]}
        reason_path = folder / "vision_reasoning.json"
        if reason_path.exists():
            payload = load(reason_path)
            models[name]["visual_reasoning_followup"] = {
                "images": payload["image_count"], "visual_greedy_correct": payload["visual_greedy_correct"],
                "paired_effect": payload["paired_vision_token_effect"], "scores": condensed(payload["results"])}
    anchor_path = ROOT / "pythia_frozen_anchor.json"
    return {"models": models, "held_architecture_forecast_comparisons": forecast_errors,
            "held_architecture_mae_delta_nll": {key: mean_absolute(forecast_errors, key)
                for key in ("calibration_energy", "width_only", "unchanged")},
            "single_dose_forecast_comparisons_above_anchor": anchored_errors,
            "single_dose_mae_delta_nll_above_anchor": {key: mean_absolute(anchored_errors, key)
                for key in ("host_anchor", "calibration_energy", "width_only", "unchanged")},
            "preserved_pythia": load(anchor_path) if anchor_path.exists() else None}


def write_curves(models, path):
    fields = ("model", "arm", "dose", "slots", "ppl_ratio", "lower_95", "upper_95", "matched_muted_ratio",
              "energy_forecast_ratio", "width_forecast_ratio")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, evidence in models.items():
            for point in evidence["host_only_curve"]:
                writer.writerow({"model": name, "arm": "host_only", "dose": point["dose"],
                                 "slots": point["total_slots"], "ppl_ratio": point["ppl_ratio"],
                                 "lower_95": point["ci95"][0], "upper_95": point["ci95"][1],
                                 "energy_forecast_ratio": point["forecast_ratio"],
                                 "width_forecast_ratio": point["width_baseline_ratio"]})
            for title, arm in evidence["arms"].items():
                writer.writerow({"model": name, "arm": title, "slots": sum(arm["slots"].values()),
                                 "ppl_ratio": arm["text_ppl_ratio"], "lower_95": arm["text_ci95"][0],
                                 "upper_95": arm["text_ci95"][1], "matched_muted_ratio": arm["matched_muted_ppl_ratio"],
                                 "energy_forecast_ratio": arm["predicted_muted_ppl_ratio"]})


def lines_for_tables(evidence):
    models = evidence["models"]
    yield "# Four-family replication results"
    yield ""
    yield "These historical runs precede the [active four-SLM study](../../REPLICATION.md). They remain available for reproducibility."
    yield ""
    yield "All percentages are changes against the same pretrained host unless stated otherwise. Text intervals are paired sentence bootstrap intervals."
    yield ""
    yield "## Host-only capacity"
    yield ""
    yield "| Host | Reclaimed per suffix MLP | Total slots | PPL change [95%] | PPL change forecast | Width-only forecast |"
    yield "|---|---:|---:|---:|---:|---:|"
    for name, host in models.items():
        for point in host["host_only_curve"]:
            interval = ", ".join(change(bound) for bound in point["ci95"])
            yield (f"| {name} | {point['dose']:.0%} | {point['total_slots']} | {change(point['ppl_ratio'])} [{interval}] | "
                   f"{change(point['forecast_ratio'])} | {change(point['width_baseline_ratio'])} |")
    yield ""
    yield "## Prospective prediction errors"
    yield ""
    yield "Mean absolute errors are in per-token nats. The supplemental forecast uses one virtual 24% intervention on a separate pre-edit probe. It was frozen for DataDecide and GPT-2."
    yield ""
    yield "| Evaluation | Doses | Source energy | Width only | Unchanged | Host-calibrated |"
    yield "|---|---:|---:|---:|---:|---:|"
    for title, comparisons, metrics in (
        ("All unseen hosts", "held_architecture_forecast_comparisons", "held_architecture_mae_delta_nll"),
        ("Above the single-dose anchor", "single_dose_forecast_comparisons_above_anchor", "single_dose_mae_delta_nll_above_anchor"),
    ):
        errors = evidence[metrics]
        fields = [f"{value:.4f}" if (value := errors.get(key)) is not None else "—"
                  for key in ("calibration_energy", "width_only", "unchanged", "host_anchor")]
        yield f"| {title} | {len(evidence[comparisons])} | {' | '.join(fields)} |"
    yield ""
    yield "| Supplemental host | Reclaimed per suffix MLP | Observed PPL change | Host-calibrated | Source energy |"
    yield "|---|---:|---:|---:|---:|"
    for row in evidence["single_dose_forecast_comparisons_above_anchor"]:
        yield (f"| {row['model']} | {float(row['dose']):.0%} | {change(math.exp(row['observed']))} | "
               f"{change(math.exp(row['host_anchor']))} | {change(math.exp(row['calibration_energy']))} |")
    yield ""
    yield "## Isolated and simultaneous installations"
    yield ""
    yield "| Host | Installation | Slots | PPL change | Same slots, writes muted | Scope typed / deep | Dot uniform / corner | OptDigits / MNIST / USPS |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for name, host in models.items():
        for arm, row in host["arms"].items():
            objective = row["objective"]
            scope = scores_for(objective.get("scope"), ("typed", "deep"))
            dot = scores_for(objective.get("dot"), ("uniform", "corners"))
            vision = scores_for(objective.get("vision"), ("optdigits_writer_pool", "mnist", "usps"))
            yield (f"| {name} | {arm} | {sum(row['slots'].values())} | {change(row['text_ppl_ratio'])} | "
                   f"{change(row['matched_muted_ppl_ratio'])} | {scope} | {dot} | {vision} |")
    yield ""
    yield "## Language retention and timing at 201 installed slots"
    yield ""
    yield "| Host | Determiner agreement | Existential quantifiers | PIQA | Setup (s) | Installation preparation (s) | Entire arm (s) | Text / image forward time ratio |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for name, host in models.items():
        row = host["arms"]["joint80"]
        language = [f"{cell['native']} → {cell['joint']}/{cell['n']}" for cell in row["paired_language"].values()]
        ratios = " / ".join(f"{row['relative_latency'][mode]:.2f}×" for mode in ("text_prefill", "modal_one_token"))
        yield (f"| {name} | {' | '.join(language)} | {host['setup_wall_seconds']:.2f} | "
               f"{row['installation_prepare_seconds']:.3f} | {row['full_arm_seconds']:.2f} | {ratios} |")
    yield ""
    yield "Timing uses five warmed CPU forward trials per mode. Setup includes checkpoint loading, corpus traces and prospective analysis. The arm includes writing the weights and scoring its tasks. Detailed language intervals and raw latency trials are in the per-model `results.json` files."
    yield ""
    yield "## Same-digit image questions"
    yield ""
    yield "| Host | Questions | Lexical cue hits | Native | Installed | Shuffled images | Internal vote muted |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for name, host in models.items():
        qa = host["arms"]["qa"]["objective"]
        outcomes = ' | '.join(f"{qa['paired_questions'][key]} / {qa['paired_choices'][key]}" for key in qa["paired_questions"])
        yield f"| {name} | {qa['n']} | {qa['cue_hits']} | {outcomes} |"
    yield ""
    yield "The four outcome columns give unrestricted / forced-choice counts."
    yield ""
    yield "## Numerical questions about pictured digits"
    yield ""
    yield "| Host | Greedy digit readout | Oracle digit | Model-emitted digit | Shuffled digit | Unknown digit | Direct pixels | Shuffled pixels |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for name, host in models.items():
        followup = host.get("visual_reasoning_followup")
        if followup:
            labels = ("oracle_digit", "self_emitted_vision_token", "shuffled_vision_tokens", "no_digit", "direct_pixels", "direct_shuffled_pixels")
            numbers = [scores_for(followup["scores"], (key,), "choice") for key in labels]
            yield f"| {name} | {followup['visual_greedy_correct']}/{followup['images']} | {' | '.join(numbers)} |"
    yield ""
    yield "The question columns use forced choices. Unrestricted scores and paired image-level intervals are in the per-model `vision_reasoning.json` files."


def change(ratio):
    return f"{ratio - 1:+.2%}"


def scores_for(section, keys, metric="greedy"):
    return " / ".join(f"{section[key][metric]}/{section[key]['n']}" for key in keys) if section else "—"


if __name__ == "__main__":
    evidence = summarize()
    path = ROOT / "summary.json"
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_curves(evidence["models"], ROOT / "capacity_curves.csv")
    (ROOT / "tables.md").write_text("\n".join(lines_for_tables(evidence)) + "\n", encoding="utf-8")
    print("Completed:", ", ".join(evidence["models"]))
    print("Prediction errors:", evidence["held_architecture_mae_delta_nll"])
