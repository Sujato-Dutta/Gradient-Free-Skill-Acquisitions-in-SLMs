"""Match each held-out selective checkpoint to the analytical gain frontier."""

import argparse
import json
from pathlib import Path

import numpy as np

from e6_summary import points_at, read, summary
from summarize_e5_supplement import CONTEXTS, measure


HERE = Path(__file__).parent
CONFIG = HERE / "e7_matching.json"
FIT_DESIGN = HERE / "e7_design.json"


def compare(folder):
    spec = read(CONFIG)
    design = read(FIT_DESIGN)
    bank = spec["bank"]
    output = {}
    for domain in spec["domains"]:
        prefix = folder / f"e5extra_{bank}_{domain}"
        base = read(Path(f"{prefix}_placement.json"))
        references = {}
        for index, gain in enumerate(spec["reference_scales"]):
            if gain == 0:
                references[str(index)] = base
                continue
            name = "CF" if gain == 1 and domain == "optdigits" else f"CF_scale_{index}"
            record = read(Path(f"{prefix}_{name}.json"))
            if record.get("relative_value_gain", 1.0) != gain:
                raise ValueError(f"Reference gain differs for {domain} and {index}")
            references[str(index)] = record
        fitted = {f"{method}_{seed}": read(Path(f"{prefix}_{method}_{seed}.json"))
                  for method in design["methods"] if method != "analytical_V" for seed in design["seeds"]}
        records = references | fitted
        for key, record in records.items():
            if any(record[field] != base[field] for field in ("manifest_sha256", "checkpoint", "image_ids", "labels")):
                raise ValueError(f"Mismatched held-out records for {domain} and {key}")
        scores = {key: {} for key in records}
        for index, category in enumerate(CONTEXTS):
            outcome, _ = measure(records, base, "raster", category, "full", spec["bootstrap"],
                                 family_seed_offset=index + 1)
            for key, obs in outcome.items():
                scores[key].update({f"{category}_{metric}": array for metric, array in obs.items()})
        story, support = measure(records, base, "raster", "story", "competent", spec["bootstrap"], family_seed_offset=4)
        for key, obs in story.items():
            scores[key]["competent_story_excess_nll"] = obs.get("excess_nll", obs["nll"] - obs["nll"])
            scores[key]["retrieval"] = np.mean([scores[key][f"{category}_first_gold_correct"]
                                               for category in ("direct", "indirect")], axis=0)
        for key in references:
            for name in spec["harm"]:
                if name.endswith("excess_nll") and name not in scores[key]:
                    nll = name.removesuffix("excess_nll") + "nll"
                    scores[key][name] = scores[key][nll] - scores[key][nll]
        reference_retrieval = np.stack([scores[key]["retrieval"] for key in references], axis=1)
        comparison = {}
        for key, record in fitted.items():
            row = scores[key]
            selected = {"retrieval": summary(row["retrieval"]), "matched": {},
                        "pure_text_retention": record["retention"], "local_skills": record["local_skills"],
                        "checkpoint_sha256": record.get("selective_checkpoint_sha256")}
            for name in spec["harm"]:
                ref = np.stack([scores[ref_key][name] for ref_key in references], axis=1)
                harm, bracket = points_at(reference_retrieval, ref, row["retrieval"], low=True)
                selected["matched"][name] = {
                    "fitted": summary(row[name]), "reference": summary(harm),
                    "fitted_minus_reference": summary(row[name] - harm),
                    "reference_scales": spec["reference_scales"][bracket[0]:bracket[0] + 2] if np.isfinite(harm[0]) else None,
                }
            comparison[key] = selected
        output[domain] = {"bank": bank, "competent_story_support": support, "fits": comparison}
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = compare(args.records)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
