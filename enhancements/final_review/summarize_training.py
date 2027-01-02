"""Paired fixed-seed P2 contrasts on identical held-out prompt families."""

import argparse
import json
from pathlib import Path

import numpy as np

from reanalyze import read
from summarize_probe import IDENTITY, IRRELEVANT, aggregate, average, stat


ARMS = ("qv", "follow", "follow_invariance")


def vectors(record):
    scored = aggregate(record["predictions"], np.array(record["labels"]), {})
    interventions = [key for key in record["permutations"]
                     if key.startswith("heldout_permutation_") and key.endswith("_norm")]
    result = {
        "relevant_js": average([scored[c][a]["js_answer"] for c in IDENTITY for a in interventions]),
        "irrelevant_js": average([scored[c][a]["js_answer"] for c in IRRELEVANT for a in interventions]),
        "relevant_follow": average([scored[c][a]["follows_target"] for c in IDENTITY for a in interventions]),
        "ordinary_retrieval": average([scored[c]["sham"]["gold_retrieval"] for c in IDENTITY]),
        "factual_digit_emission": scored["factual"]["sham"]["digit_emission"],
    }
    if "absolute_continuation_nll" in scored["story"]["sham"]:
        result["ordinary_story_nll"] = scored["story"]["sham"]["absolute_continuation_nll"]
    return result


def parse(paths):
    fitted = {}
    trials = {}
    references = {}
    for path in paths:
        if path.name.startswith("p2cf_"):
            record = read(path)
            if record["domain"] in references:
                raise ValueError("Multiple analytical reference records for one domain")
            references[record["domain"]] = record
            continue
        if not path.name.startswith("p2_"):
            continue
        record = read(path)
        if "predictions" not in record:
            key = record.get("arm"), record.get("seed")
            if key in fitted:
                raise ValueError(f"Multiple training records for {key}")
            fitted[key] = record
            continue
        _, left, domain, slurm_id = path.stem.rsplit("_", 3)
        seed = int(left)
        arm = path.name.removeprefix("p2_").split(f"_{seed}_", 1)[0]
        key = domain, seed, arm
        if key in trials:
            raise ValueError(f"Multiple test records for {key}")
        trials[key] = record
    return fitted, trials, references


def report(paths):
    training, trials, references = parse(paths)
    result = {}
    all_valid = True
    fields = ("image_ids", "labels", "manifest_sha256", "prompt_manifest_sha256", "prompts", "delays")

    def input_signature(row):
        maps = {k: v for k, v in row["permutations"].items()
                if k == "sham" or k.startswith("heldout_permutation_") and k.endswith("_norm")}
        return tuple(row[k] for k in fields) + (maps, row["replay"].get("portability_gate_sha256"))

    for domain in ("optdigits", "mnist"):
        complete_seeds = sorted({key[1] for key in trials if key[0] == domain and all(
            (domain, key[1], arm) in trials and (arm, key[1]) in training for arm in ARMS
        )})
        if not complete_seeds:
            continue
        seed_results = {}
        all_vectors = {}
        signature = None
        backend = None
        for seed in complete_seeds:
            arm_results = {}
            arm_vectors = {}
            base = training["qv", seed]
            for arm in ARMS:
                observed = trials[domain, seed, arm]
                train = training[arm, seed]
                current = input_signature(observed)
                if current[-1] != train.get("portability_gate_sha256"):
                    raise ValueError("A P2 result was produced with an unexpected checkpoint lineage.")
                if "trained_overlay_sha256" in train and observed["qv_checkpoint_sha256"] != train["trained_overlay_sha256"]:
                    raise ValueError("The evaluated overlay differs from the retained training checkpoint.")
                lineage = train.get("training_device"), observed.get("scoring_device")
                if backend is not None and backend != lineage:
                    raise ValueError("P2 methods and seeds did not share training and scoring devices.")
                backend = lineage
                if signature is not None and signature != current:
                    raise ValueError("P2 cohort varies by method or seed")
                signature = current
                vec = vectors(observed)
                worst = max(r["ci95"][1] for r in train["retention"].values())
                local = {task: {
                    "correct": score["greedy"]["correct"],
                    "n": score["greedy"]["n"],
                    "change": (score["greedy"]["correct"] - base["local_skills"][task]["greedy"]["correct"])
                    / score["greedy"]["n"],
                } for task, score in train["local_skills"].items()}
                if arm == "follow_invariance":
                    all_valid &= worst <= 1.05 and min(r["change"] for r in local.values()) >= -0.03
                arm_vectors[arm] = vec
                arm_results[arm] = {"metrics": {k: stat(v) for k, v in vec.items()},
                                    "local": local, "worst_ppl_upper_ratio": worst}
            all_vectors[seed] = arm_vectors
            seed_results[seed] = arm_results
        compatible = set.intersection(*(set(v) for arms in all_vectors.values() for v in arms.values()))
        pooled = {arm: {k: average([seq[arm][k] for seq in all_vectors.values()]) for k in sorted(compatible)}
                  for arm in ARMS}
        comparisons = {
            reference: {key: stat(pooled["follow_invariance"][key] - ref)
                        for key, ref in pooled[reference].items()}
            for reference in ("qv", "follow")
        }
        result[domain] = {"complete_seeds": complete_seeds, "per_seed": seed_results,
                          "training_device": backend[0], "scoring_device": backend[1],
                          "fixed_seed_panel": {arm: {k: stat(v) for k, v in seq.items()}
                                               for arm, seq in pooled.items()},
                          "follow_invariance_minus_reference": comparisons}
        if domain in references:
            reference = references[domain]
            if input_signature(reference) != signature:
                raise ValueError("The zero-update CF reference uses a different test or checkpoint lineage.")
            control = vectors(reference)
            result[domain]["zero_update_CF"] = {key: stat(v) for key, v in control.items()}
            result[domain]["follow_invariance_minus_CF"] = {
                key: stat(pooled["follow_invariance"][key] - control[key]) for key in sorted(set(control) & compatible)
            }
    gate = None
    if result.get("optdigits", {}).get("complete_seeds") == [62721, 62722, 62723]:
        c = result["optdigits"]["follow_invariance_minus_reference"]["qv"]
        gate = all_valid and c["irrelevant_js"]["ci95"][1] < 0 and c["relevant_follow"]["ci95"][0] >= -0.03 and c["ordinary_retrieval"]["ci95"][0] >= -0.03
    return {"domains": result, "eligible_for_five_bank_replication": gate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("records", type=Path, nargs="+")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report(args.records), stream, indent=2, allow_nan=False)
        stream.write("\n")
