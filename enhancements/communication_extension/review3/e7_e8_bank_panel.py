"""Reuse matched held-out and causal predictions for the five-bank QV comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from e6_summary import PROTOCOL, read, summary, weights
from summarize_e5_supplement import CONTEXTS, measure


def align_selective(base, raw):
    if (base["bank"], base["domain"], base["image_ids"], base["labels"], base["manifest_sha256"]) != (
        raw["recipient"], raw["domain"], raw["ids"], raw["labels"], raw["manifest_sha256"]
    ) or raw["arm"] != "selective":
        raise ValueError("Selective trials and E5 placement are not paired")
    scores = raw["transport"][base["bank"]]["scores"]
    if list(scores) != list(base["results"]["raster"]):
        raise ValueError("Selective replay is missing a held-out template or delay")
    aliases = np.asarray(raw["digit_aliases"])
    expected = np.asarray(raw["digit_ids"])[base["labels"]]
    rows = {}
    for key, reference in base["results"]["raster"].items():
        prediction = scores[key]
        answers = np.asarray(prediction["answer_ids"])
        identity = key.split("/")[0] in ("direct", "indirect")
        nll = prediction["tail_nll"]
        if answers.shape != expected.shape or (
            not identity and (prediction["tail_tokens"] != reference["scored_tokens"] or len(nll) != len(expected))
        ):
            raise ValueError(f"Mismatched continuation targets in {key}")
        rows[key] = {
            "first_gold_correct": answers == expected if identity else [],
            "all_gold_correct": answers == expected if identity else [],
            "digit_emission": np.isin(answers, aliases),
            "nll": [] if identity else nll,
            "kl": [],
            "scored_tokens": reference["scored_tokens"],
        }
    return {"results": {"raster": rows}}


def local_teacher_accuracy(raw, spec):
    labels = np.asarray(raw["labels"])
    teacher = np.asarray(raw["transport"][raw["recipient"]]["recipient_teacher"])
    if labels.shape != teacher.shape:
        raise ValueError("E8 local decisions are not aligned with the raster labels")
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    draws = weights(np.random.default_rng(spec["seed"]), spec["draws"], groups)
    return draws @ (labels == teacher) / len(labels)


def paired_e5(folder, bank, domain):
    stem = folder / f"e5_{bank}_{domain}"
    source = Path(f"{stem}_placement.json")
    payload = source.read_bytes()
    base = json.loads(payload)
    cf = read(Path(f"{stem}_counterfactual_value.json"))
    if (base["arm"], cf["arm"]) != ("placement", "counterfactual_value") or any(
        cf[key] != base[key] for key in ("bank", "domain", "image_ids", "labels", "checkpoint")
    ) or cf["hashes"] != (base["hashes"] | {"placement_record": sha256(payload).hexdigest()}):
        raise ValueError("Counterfactual and placement records have different provenance")

    def adapt(record):
        gold = np.asarray(record["digits"])[record["labels"]]
        raster = {}
        for key, row in record["raster"].items():
            top = np.asarray(row["answer_ids"])
            identity = key.split("/")[0] in ("direct", "indirect")
            correct = top == gold if identity else top == row["first_continuation_id"]
            raster[key] = {
                "first_gold_correct": correct,
                "all_gold_correct": correct if identity else [],
                "digit_emission": np.isin(top, record["digit_aliases"]),
                "nll": row["tail_nll"] if not identity else [],
                "kl": [],
                "scored_tokens": max(1, row["tail_tokens"]),
            }
        return {key: record[key] for key in ("bank", "domain", "image_ids", "labels", "checkpoint")} | {
            "manifest_sha256": record["hashes"]["locked_inputs"],
            "results": {"raster": raster},
        }

    return adapt(base) | {"frozen_subsets": {"competent": base["placement_competent_rows"]}}, adapt(cf)


def contrasts(base, cf, selective, spec):
    selective_rows = {
        key: (row | {"nll": []} if key.split("/")[0] in ("direct", "indirect") else row)
        for key, row in selective["results"]["raster"].items()
    }
    comparison = {"CF": cf, "selective": {"results": {"raster": selective_rows}}}
    deltas = {}
    supports = {}
    for index, category in enumerate(CONTEXTS):
        subsets = ("full", "competent") if category == "story" else ("full",)
        for subset in subsets:
            scores, support = measure(comparison, base, "raster", category, subset, spec,
                                      family_seed_offset=index + 1)
            prefix = f"{category}/{subset}"
            supports[prefix] = support
            metrics = ("first_gold_correct", "digit_emission") if category in ("direct", "indirect") else (
                "digit_emission", "excess_nll"
            )
            for metric in metrics:
                fitted, reference = (scores[arm][metric] for arm in ("selective", "CF"))
                deltas[f"{prefix}/{metric}"] = {
                    "selective": fitted, "CF": reference, "selective_minus_CF": fitted - reference,
                }
    deltas["identity/retrieval"] = {
        arm: (deltas["direct/full/first_gold_correct"][arm] + deltas["indirect/full/first_gold_correct"][arm]) / 2
        for arm in ("selective", "CF", "selective_minus_CF")
    }
    return deltas, supports


def per_bank(folder, bank, domain, spec):
    base, cf = paired_e5(folder, bank, domain)
    selective = read(folder / f"e8_{bank}_{domain}_selective.json")
    deltas, supports = contrasts(base, cf, align_selective(base, selective), spec)
    for arm in ("D2", "CF"):
        raw = read(folder / f"e8_{bank}_{domain}_{arm}.json")
        if (raw["recipient"], raw["domain"], raw["arm"], raw["ids"], raw["labels"], raw["manifest_sha256"]) != (
            bank, domain, arm, selective["ids"], selective["labels"], selective["manifest_sha256"]
        ):
            raise ValueError("The local teacher accuracy uses different images")
        draws = local_teacher_accuracy(raw, spec)
        if not np.array_equal(draws, local_teacher_accuracy(selective, spec)):
            raise ValueError("Recorded native classifier decisions differ across E8 comparison arms")
    local = read(folder / f"e7_local_retention_{bank}.json")
    if local["bank"] != bank or local["selective_checkpoint_sha256"] != selective["selective_checkpoint_sha256"][bank]:
        raise ValueError("Local retention audit and causal test use different checkpoints")
    distribution = local["heldout_rasters"][domain]
    if distribution["ids"] != selective["ids"] or distribution["labels"] != selective["labels"]:
        raise ValueError("Local recognizer and E8 trials use different held-out rasters")
    arms = distribution["arms"]
    labels = np.asarray(distribution["labels"])
    tokens = np.asarray(selective["digit_ids"])[labels]
    resample = weights(np.random.default_rng(spec["seed"]), spec["draws"],
                       [np.flatnonzero(labels == label) for label in np.unique(labels)])
    for output, target in (("teacher", labels), ("vocabulary_top1", tokens)):
        deltas[f"local/{output}"] = {
            arm: resample @ (np.asarray(row[output]) == target) / len(labels) for arm, row in arms.items()
        }
    deltas["local/native_teacher_from_E8"] = {"placement": local_teacher_accuracy(selective, spec)}
    return deltas, supports, local["retention"]


def summarize_metrics(metrics):
    return {metric: {arm: summary(draw) for arm, draw in values.items()} for metric, values in metrics.items()}


def anchor(folder):
    spec = read(PROTOCOL)["bootstrap"]
    bank = "60101"
    results = {}
    for domain in ("optdigits", "mnist"):
        base, cf = paired_e5(folder, bank, domain)
        seeds = {}
        for seed in (62721, 62722, 62723):
            result = read(folder / f"e5extra_{bank}_{domain}_selective_QV_{seed}.json")
            if any(result[key] != base[key] for key in
                   ("bank", "domain", "image_ids", "labels", "manifest_sha256", "checkpoint")):
                raise ValueError("Anchor selective predictions and E5 controls are not paired")
            values, support = contrasts(base, cf, result, spec)
            seeds[seed] = {
                "metrics": summarize_metrics(values), "support": support,
                "ppl_worst_upper": max(row["ci95"][1] for row in result["retention"].values()),
                "local_skills": result["local_skills"],
            }
        results[domain] = seeds
    return {"scope": "Anchor bank only, three frozen QV seeds. Analytical comparison at the frozen gain.",
            "datasets": results}


def run(folder):
    config = read(PROTOCOL)
    result = {}
    for domain in ("optdigits", "mnist"):
        banks = {bank: per_bank(folder, bank, domain, config["bootstrap"]) for bank in config["banks"]}
        first = next(iter(banks.values()))[0]
        result[domain] = {
            "fixed_bank_mean": {metric: {
                arm: summary(np.mean([row[0][metric][arm] for row in banks.values()], axis=0))
                for arm in comparisons
            } for metric, comparisons in first.items()},
            "per_bank": {bank: {
                "metrics": summarize_metrics(row[0]),
                "support": row[1],
                "retention": row[2],
            } for bank, row in banks.items()},
        }
    return {
        "scope": "The development-selected method and predesignated seed in each bank. "
                 "Held-out E8 selective diagonal scores are paired against E5 placement and CF at the frozen gain. "
                 "The separate E7 gain frontier provides matched-retrieval estimates on the anchor bank.",
        "datasets": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--anchor", action="store_true")
    args = cli.parse_args()
    results = anchor(args.records) if args.anchor else run(args.records)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
