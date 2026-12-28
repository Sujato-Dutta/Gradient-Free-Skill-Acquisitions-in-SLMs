"""Evaluate each E6 bank at the registered pooled retrieval targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from e6_summary import ENDPOINTS, METHODS, PROTOCOL, points_at, read, summary, weights


def compare(folder, pooled):
    protocol = read(PROTOCOL)
    gains = protocol["E6"]["gain_labels"]
    banks = protocol["banks"]
    expected = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    if pooled["bank_count"] != len(banks):
        raise ValueError("Use the completed five-bank frontier for target selection")
    targets = {metric: [r["target"] for r in pooled["matched_operating_points"][metric]["retrieval"]["comparisons"]]
               for metric in ENDPOINTS}
    first = read(folder / f"{banks[0]}-D2-0.json")
    ids, labels = first["ids"], np.asarray(first["labels"])
    draws = protocol["bootstrap"]["draws"]
    rng = np.random.default_rng(protocol["bootstrap"]["seed"])
    img = weights(rng, draws, [np.flatnonzero(labels == c) for c in np.unique(labels)])
    img /= img.sum(axis=1, keepdims=True)
    corpora = first["retention"]
    text = {name: weights(rng, draws, [np.arange(len(row["tokens"]))]) for name, row in corpora.items()}
    results = {}
    for bank in banks:
        values = {}
        for method in METHODS:
            rows = [read(folder / f"{bank}-{method if gain != '0' else 'D2'}-{gain.replace('/', '_')}.json")
                    for gain in gains]
            for gain, row in zip(gains, rows, strict=True):
                if (row["bank"], row["gain"], row["ids"], row["labels"], row["protocol_sha256"]) != (
                        bank, gain, ids, labels.tolist(), expected):
                    raise ValueError(f"Unexpected E6 row for {bank} and gain {gain}")
            estimates = {key: img @ np.asarray([r[key] for r in rows]).T
                         for key in ("retrieval", "unrelated_emission", "excess_nll")}
            ppl = []
            for name, w in text.items():
                tokens = corpora[name]["tokens"]
                if any(r["retention"][name]["tokens"] != tokens for r in rows):
                    raise ValueError(f"Different text units for {bank} and {name}")
                nll = np.asarray([r["retention"][name]["nll_delta"] for r in rows]).T
                ppl.append(np.expm1((w @ nll) / (w @ tokens)[:, None]))
            estimates["worst_ppl"] = np.maximum.reduce(ppl)
            values[method] = estimates
        original, calibrated = (values[method] for method in METHODS)
        matched = {}
        for metric, levels in targets.items():
            matched[metric] = []
            for target in levels:
                a, _ = points_at(original["retrieval"], original[metric], target, low=True)
                b, _ = points_at(calibrated["retrieval"], calibrated[metric], target, low=True)
                matched[metric].append({"target": target, "original": summary(a), "calibrated": summary(b),
                                        "calibrated_minus_original": summary(b - a)})
        idx = gains.index(protocol["E6"]["anchor"])
        fixed = {name: summary(calibrated[name][:, idx] - original[name][:, idx]) for name in original}
        results[bank] = {"matched_retrieval": matched, "fixed_gain_change": fixed}
    counts = {}
    for metric, levels in targets.items():
        counts[metric] = []
        for index, target in enumerate(levels):
            entries = [x["matched_retrieval"][metric][index]["calibrated_minus_original"] for x in results.values()]
            supported = [x for x in entries if x["estimate"] is not None]
            counts[metric].append({"target": target, "banks_with_overlap": len(supported),
                                   "negative_point_estimate": sum(x["estimate"] < 0 for x in supported),
                                   "negative_95_interval": sum(x["ci95"] is not None and x["ci95"][1] < 0
                                                               for x in supported)})
    return {"protocol_sha256": expected, "scope": "Five registered banks at the pooled retrieval targets",
            "banks": results, "direction_counts": counts}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("pooled", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = compare(args.records, read(args.pooled))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
