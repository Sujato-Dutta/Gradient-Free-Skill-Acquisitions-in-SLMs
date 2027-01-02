"""Paired summaries for P1/P2/P5 JSONs without loading model checkpoints."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from reanalyze import image_weights, read


IDENTITY = ("direct", "indirect")
IRRELEVANT = ("factual", "story", "ignore", "distractor")


def stat(values):
    finite = values[1:][np.isfinite(values[1:])]
    return {"estimate": float(values[0]) if np.isfinite(values[0]) else None,
            "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
            "supported_draws": len(finite)}


def average(values):
    return np.mean(np.stack(values), axis=0)


def aggregate(rows, labels, support):
    weights_i = np.vstack([np.ones(len(labels)), image_weights(labels)])
    families = defaultdict(lambda: defaultdict(list))
    for key, entry in rows.items():
        category, family, _ = key.split("/")
        families[category][family].append(entry)
    metrics = {}
    for category, group in families.items():
        families_order = list(group.values())
        rng = np.random.default_rng(62713 + (IDENTITY + IRRELEVANT).index(category) + 1)
        n = len(group)
        weights_f = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=10000)])
        values = {}
        for arm, fields in families_order[0][0].items():
            select = np.array(support.get(arm, np.ones(len(labels))), dtype=float)
            denominator = weights_i @ select
            values[arm] = {}
            for field, value in fields.items():
                if value is None:
                    continue
                per_image_family = np.stack([
                    np.mean([r[arm][field] for r in family], axis=0) for family in families_order
                ])
                numerator = np.einsum("bi,bi->b", weights_f @ (per_image_family * select), weights_i)
                d = n * denominator
                values[arm][field] = np.divide(numerator, d, out=np.full(len(d), np.nan), where=d > 0)
        metrics[category] = values
    return metrics


def analyze(record):
    labels = np.asarray(record["labels"])
    raw = record["predictions"]
    primary = aggregate(raw, labels, {})
    verified = aggregate(raw, labels, record["local_verified"])
    results = {}
    for name, source in (("all_images", primary), ("locally_verified", verified)):
        scores = {}
        for arm in next(iter(source.values())):
            fields = {category: {field: stat(v) for field, v in by_arm[arm].items()} for category, by_arm in source.items()}
            relevant = average([source[category][arm]["js_answer"] for category in IDENTITY])
            unrelated = average([source[category][arm]["js_answer"] for category in IRRELEVANT])
            follow = average([source[category][arm]["follows_target"] for category in IDENTITY])
            sham = average([source[category][arm]["sham_follows_target"] for category in IDENTITY])
            scores[arm] = {"categories": fields, "relevant_js": stat(relevant), "irrelevant_js": stat(unrelated),
                           "selectivity_gap": stat(relevant - unrelated), "relevant_follow_minus_sham": stat(follow - sham)}
        heldout = [name for name in scores if name.startswith("heldout_permutation_") and name.endswith("_norm")]
        relevance_change = average([source[k][arm]["js_answer"] for k in IDENTITY for arm in heldout])
        irrelevance_change = average([source[k][arm]["js_answer"] for k in IRRELEVANT for arm in heldout])
        results[name] = {"per_intervention": scores, "norm_matched_noncyclic_mean": {
            "relevant_js": stat(relevance_change), "irrelevant_js": stat(irrelevance_change),
            "selectivity_gap": stat(relevance_change - irrelevance_change)}}
    return {key: record[key] for key in ("bank", "domain", "arm", "runtime_sec", "qv_checkpoint_sha256")} | {
        "image_count": len(labels), "prompt_delays": record["delays"],
        "verified_counts": {k: sum(v) for k, v in record["local_verified"].items()}, **results,
    }


def paired_mechanisms(cf, qv):
    for key in ("bank", "domain", "image_ids", "labels", "manifest_sha256", "prompts", "delays", "permutations"):
        if cf[key] != qv[key]:
            raise ValueError(f"Mismatched probe cohort: {key}")
    if cf["replay"]["original_token_replay"] != qv["replay"]["original_token_replay"]:
        raise ValueError("The models were reconstructed from different placements.")
    labels = np.asarray(cf["labels"])
    original = aggregate(cf["predictions"], labels, {})
    selective = aggregate(qv["predictions"], labels, {})
    interventions = ("heldout_permutation_1_norm", "heldout_permutation_2_norm",
                     "exchange_values_frozen_attention", "exchange_attention_frozen_values",
                     "mute_classifier_specific_image_value")
    results = {}
    for intervention in interventions:
        metrics = {}
        for field in ("js_answer", "answer_residual_delta_l2", "baseline_image_attention", "image_attention_change",
                      "continuation_nll_change", "follows_target", "target_minus_original_logit_change"):
            for panel, categories in (("relevant", IDENTITY), ("irrelevant", IRRELEVANT), ("story", ("story",))):
                if any(field not in source[c][intervention] for source in (original, selective) for c in categories):
                    continue
                x = average([original[c][intervention][field] for c in categories])
                y = average([selective[c][intervention][field] for c in categories])
                metrics[f"{panel}/{field}"] = {"CF": stat(x), "QV": stat(y), "QV_minus_CF": stat(y-x)}
        results[intervention] = metrics
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("records", type=Path, nargs="+")
    args = parser.parse_args()
    records = {p.name: read(p) for p in args.records}
    report = {name: analyze(record) for name, record in records.items()}
    for key in ("optdigits", "mnist"):
        qv = [r for r in records.values() if r["domain"] == key and r["arm"] == "QV"]
        cf = [r for r in records.values() if r["domain"] == key and r["arm"] == "CF"]
        if len(cf) == 1 and len(qv) == 1:
            report[f"paired_mechanisms/{key}"] = paired_mechanisms(cf[0], qv[0])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
