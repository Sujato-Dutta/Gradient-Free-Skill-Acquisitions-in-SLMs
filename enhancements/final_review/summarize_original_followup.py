"""Compare original-lineage causal probes with paired image and prompt draws."""

import argparse
from pathlib import Path

import numpy as np

from cpu_frozen_followup import write
from reanalyze import BANKS, read
from summarize_probe import IDENTITY, IRRELEVANT, aggregate, average, stat


def inputs(record):
    return {key: record[key] for key in (
        "image_ids", "labels", "manifest_sha256", "prompt_manifest_sha256", "prompts", "delays", "permutations",
    )}


def outcomes(record):
    bins = aggregate(record["predictions"], np.asarray(record["labels"]), {})
    maps = [name for name in record["permutations"] if name.startswith("heldout_permutation_")]
    metrics = {}
    for label, categories in (("relevant", IDENTITY), ("irrelevant", IRRELEVANT)):
        for field in ("js_answer", "follows_target", "answer_residual_delta_l2", "baseline_image_attention"):
            metrics[f"{label}/{field}"] = average([bins[c][name][field] for c in categories for name in maps])
        for name in ("exchange_values_frozen_attention", "exchange_attention_frozen_values",
                     "mute_classifier_specific_image_value"):
            for field in ("js_answer", "answer_residual_delta_l2"):
                metrics[f"{label}/{name}/{field}"] = average([bins[c][name][field] for c in categories])
    metrics["relevant/retrieval"] = average([bins[c]["sham"]["gold_retrieval"] for c in IDENTITY])
    metrics["selectivity_gap"] = metrics["relevant/js_answer"] - metrics["irrelevant/js_answer"]
    return metrics


def summarize(paths):
    by_domain = {}
    for path in paths:
        record = read(path)
        replay = record["replay"]
        if not replay["eligible"] or not replay["original_bundle_sha256"]:
            raise ValueError(f"Record lacks a successful original-bundle replay: {path}")
        by_domain.setdefault(record["domain"], []).append((path, record))
    report = {}
    for domain, records in by_domain.items():
        if any(inputs(record) != inputs(records[0][1]) for _, record in records):
            raise ValueError(f"Original comparisons use different {domain} evaluation panels")
        by_bank = {}
        for path, record in records:
            bank = record["bank"]
            arm = record["qv_checkpoint_sha256"] or "CF"
            group = by_bank.setdefault(bank, {})
            if arm in group:
                raise ValueError(f"Duplicate arm {domain}/{bank}/{arm}")
            group[arm] = (path.name, record["replay"], record["scoring_device"], outcomes(record))
        contrasts = {}
        per_bank = {}
        for bank, group in sorted(by_bank.items()):
            anchor = group["CF"]
            causal = {}
            for arm, (filename, replay, device, metrics) in group.items():
                if replay != anchor[1] or device != anchor[2]:
                    raise ValueError(f"Different replay or scoring backend within {domain}/{bank}")
                if arm != "CF":
                    causal[arm] = {key: val - anchor[3][key] for key, val in metrics.items()}
            per_bank[bank] = {
                "records": {arm: row[0] for arm, row in group.items()},
                "arms": {arm: {k: stat(val) for k, val in row[3].items()} for arm, row in group.items()},
                "QV_minus_CF_by_checkpoint": {arm: {k: stat(val) for k, val in row.items()}
                                             for arm, row in causal.items()},
            }
            if causal:
                contrasts[bank] = {key: average([item[key] for item in causal.values()]) for key in anchor[3]}
        pooled = {}
        if contrasts:
            pooled = {k: stat(average([v[k] for v in contrasts.values()])) for k in next(iter(contrasts.values()))}
        report[domain] = {"per_bank": per_bank, "paired_fixed_bank_mean": pooled,
                          "all_five_banks": set(contrasts) == set(BANKS),
                          "compared_banks": sorted(contrasts)}
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("records", type=Path, nargs="+")
    args = cli.parse_args()
    write(args.output, summarize(args.records))
