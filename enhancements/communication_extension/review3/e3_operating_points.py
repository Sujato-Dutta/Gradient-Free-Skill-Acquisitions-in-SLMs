"""Exploratory replay of the frozen E3 probe at prespecified operating points."""

import argparse
import json
from pathlib import Path

import numpy as np


VIEW = "residual_block_1"
FNR_TARGETS = (0.0, 0.01, 0.025, 0.05, 0.10)


def archive_panel(record):
    probe = record["classifications"][VIEW]
    scores = np.asarray(probe["scores"])
    names = np.asarray(probe["labels_by_prompt_delay"], dtype=bool)
    if scores.ndim != 2 or scores.shape != (len(names), len(record["eval_ids"])):
        raise ValueError("E3 score and label panels differ")
    return scores, names


def rates(scores, relevant, threshold):
    keep = scores >= threshold
    return {
        "false_negative_rate": float((~keep[relevant]).mean()),
        "false_positive_rate": float(keep[~relevant].mean()),
        "false_negatives": int((~keep[relevant]).sum()),
        "positive_trials": int(keep[relevant].size),
    }


def replay(record, panel):
    from cpu_frozen_contexts import context_score, digit_aliases
    from cpu_frozen_followup import require_cpu
    from cpu_f5_routing import measures, suppress_value
    from e3_accessibility_retry import (capture, evaluate, fit, installation, load_design,
                                       random_views, rows)
    from inference import torch
    from summarize_frozen_followup import Bootstrap, interval

    require_cpu()
    protocol, locked = load_design()
    spec = protocol["E3"]
    archived, relevant = archive_panel(record)
    thresholds = {"registered_midpoint": 0.0} | {
        f"target_fnr_{target:g}": float(np.quantile(archived[relevant], target, method="inverted_cdf"))
        for target in FNR_TARGETS
    }
    with torch.inference_mode():
        c, _, _ = installation(record["bank"], panel)
        fit_ids, eval_ids = record["fit_ids"], record["eval_ids"]
        roles = c.panel["cohorts"]["digit_roles"]
        expected_fit = [i for k in range(10) for i in
                        [j for j in roles[spec["fit_role"]] if int(c.labels[j]) == k][:spec["fit_images_per_digit"]]]
        if fit_ids != expected_fit or eval_ids != roles[spec["evaluation_role"]] or set(fit_ids) & set(eval_ids):
            raise ValueError("The replay does not use the original E3 splits")
        train, test = (c.image(c.pixels[ix], c.source.vision.mode) for ix in (fit_ids, eval_ids))
        labels = c.labels[eval_ids].numpy()
        aliases = digit_aliases(c.host)
        bootstrap = Bootstrap(protocol, labels)
        random = random_views(c, protocol["bootstrap"]["seed"])
        prompts = locked["probes"]["E3_evaluation"]
        base, _ = evaluate(c, c.delta, test, spec, prompts, random, {}, "placement", aliases)

        def score(probe, threshold, restore_identity=False):
            predictions = {"raster": {}}
            collected = []
            with capture(c) as state:
                for category, family, delay, pads, stem, tail in rows(c.host, prompts, spec["delays"]):
                    position = len(pads) + len(stem)

                    def allowed(_query):
                        scores = state[VIEW].double() @ probe["direction"] - probe["offset"]
                        collected.extend(scores[:, position].tolist())
                        mask = scores >= threshold
                        if restore_identity and category == "identity":
                            mask[:, position] = True
                        return mask

                    with suppress_value(c, c.delta, allowed):
                        predictions["raster"][f"{category}/{family}/{delay}"] = context_score(
                            c.host, test, pads, stem, tail, aliases
                        )
            return predictions, np.asarray(collected).reshape(archived.shape)

        def correct(predictions):
            return np.stack([r["answer_ids"] for k, r in predictions["raster"].items()
                             if k.startswith("identity/")]) == c.digits.numpy()[labels]

        def metrics(predictions):
            return measures(predictions, base, labels, c.digits.numpy(), aliases.numpy(), bootstrap)

        def paired_accuracy(delta):
            return interval(bootstrap.sample(delta.mean(axis=0)))

        with c.value_edit(c.delta):
            probe = fit(c, spec, locked["probes"]["E3_fit"], train, random)[VIEW]
            unsuppressed, _ = evaluate(c, c.delta, test, spec, prompts, random, {}, "unsuppressed", aliases)
            before = correct(unsuppressed)
            result = {}
            midpoint = None
            for key, threshold in thresholds.items():
                predictions, scores = score(probe, threshold)
                after = correct(predictions)
                lost = before & ~after
                row = {
                    "threshold": threshold,
                    "classification": rates(scores, relevant, threshold),
                    "behavior": metrics(predictions),
                    "retrieval_change_vs_unsuppressed": paired_accuracy(after.astype(float) - before),
                    "baseline_correct_lost_with_answer_mask_off": paired_accuracy(lost & (scores[relevant] < threshold)),
                    "baseline_correct_lost_with_answer_mask_on": paired_accuracy(lost & (scores[relevant] >= threshold)),
                }
                if key == "registered_midpoint":
                    midpoint = after
                    expected = record["metrics"][VIEW]["identity_accuracy"]["point"]
                    if abs(row["behavior"]["identity_accuracy"]["point"] - expected) > 1e-7:
                        raise ValueError("Original E3 midpoint does not replay")
                    if not np.allclose(scores, archived, atol=1e-5, rtol=1e-5):
                        raise ValueError("Original E3 probe scores do not replay")
                result[key] = row
            rescue, _ = score(probe, 0.0, restore_identity=True)
        c.host.verify_head()
        return {
            "bank": record["bank"],
            "view": VIEW,
            "scope": "Post hoc development-panel diagnostic with a frozen probe. No E4 gate changes.",
            "unsuppressed": metrics(unsuppressed),
            "operating_points": result,
            "identity_answer_only_oracle_rescue": metrics(rescue),
            "oracle_rescue_retrieval_change_vs_midpoint": paired_accuracy(correct(rescue).astype(float) - midpoint),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.panel) != bool(args.output):
        parser.error("Supply both --panel and --output to run the development replay")
    record = json.loads(args.record.read_bytes())
    if args.panel is None:
        scores, relevant = archive_panel(record)
        print(json.dumps({"bank": record["bank"], "midpoint": rates(scores, relevant, 0.0)}))
    else:
        result = replay(record, args.panel)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
