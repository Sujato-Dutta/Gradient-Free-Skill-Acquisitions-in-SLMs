"""Paired image and template intervals for unwanted-response interventions."""

import argparse
import json
from pathlib import Path

import numpy as np

from e6_summary import PROTOCOL, divide, read, summary, weights


def shifted_assignment(count, seed):
    """Deterministic derangement shared by all banks in a dataset."""
    if count < 2:
        raise ValueError("A shuffled-raster control requires at least two images")
    rng = np.random.default_rng(seed)
    order = np.arange(count)
    for i in range(count - 1, 0, -1):
        j = rng.integers(i)
        order[i], order[j] = order[j], order[i]
    return order


def report(path, reduce=summary):
    record = read(path)
    spec = read(PROTOCOL)["bootstrap"]
    recipient = record["recipient"]
    diagonal = record["transport"][recipient]
    aliases = np.array(record["digit_aliases"])
    digits = np.array(record["digit_ids"])
    labels = np.array(record["labels"])
    shuffle_seed = spec["seed"] + (1 if record["domain"] == "mnist" else 0)
    shuffle = shifted_assignment(len(labels), shuffle_seed)
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    rng = np.random.default_rng(spec["seed"])
    wi = weights(rng, spec["draws"], groups)
    output = {}
    for category in ("direct", "indirect", "factual", "story", "ignore", "distractor"):
        keys = [k for k in diagonal["scores"] if k.startswith(category + "/")]
        if not keys:
            continue
        families = sorted({k.split("/")[1] for k in keys}, key=int)
        by_family = [[k for k in keys if k.split("/")[1] == family] for family in families]
        wf = weights(rng, spec["draws"], [np.arange(len(families))])

        def ratio(values, eligible, n=None):
            val = np.broadcast_to(values, (len(keys), len(labels)))
            mask = np.broadcast_to(eligible, val.shape)
            scale = np.ones((len(keys), 1)) if n is None else np.asarray(n)[:, None]
            numerator = np.stack([(val * mask * scale)[[keys.index(k) for k in family]].sum(0) for family in by_family])
            denominator = np.stack([(mask * scale)[[keys.index(k) for k in family]].sum(0) for family in by_family])
            return divide(np.einsum("bi,bi->b", wf @ numerator, wi), np.einsum("bi,bi->b", wf @ denominator, wi))

        def field(rows, key):
            return np.array([rows[k][key] for k in keys])

        normal = field(diagonal["scores"], "answer_ids")
        muted = field(diagonal["mute"], "answer_ids")
        emission = np.isin(normal, aliases)
        muted_emit = np.isin(muted, aliases)
        result = {"templates": len(families), "images": len(labels),
                  "digit_emission": reduce(ratio(emission, True)),
                  "mute_emission_change": reduce(ratio(muted_emit.astype(float) - emission, True)),
                  "switches": {}, "swaps": {}}
        if category in ("direct", "indirect"):
            expected = digits[labels]
            result["retrieval"] = reduce(ratio(normal == expected, True))
            result["mute_retrieval_change"] = reduce(ratio((muted == expected).astype(float) - (normal == expected), True))
        else:
            nll_before = field(diagonal["scores"], "tail_nll")
            nll_after = field(diagonal["mute"], "tail_nll")
            lengths = [diagonal["scores"][k]["tail_tokens"] for k in keys]
            result["continuation_nll"] = reduce(ratio(nll_before, True, lengths))
            result["mute_nll_change"] = reduce(ratio(nll_after - nll_before, True, lengths))
        for s, row in diagonal["switches"].items():
            changed = field(row["scores"], "answer_ids")
            verified = np.array(row["verified"])
            emitted = np.isin(changed, aliases)
            follows = changed == row["target"]
            sham = normal == row["target"]
            shuffle_follow = changed[:, shuffle] == row["target"]
            shuffle_emit = emitted[:, shuffle]
            result["switches"][s] = {
                "verified_images": int(verified.sum()),
                "verified_emission_events": int((verified & emitted).sum()),
                "following": reduce(ratio(follows, verified)),
                "sham": reduce(ratio(sham, verified)),
                "following_minus_sham": reduce(ratio(follows.astype(float) - sham, verified)),
                "following_given_emission": reduce(ratio(follows, verified & emitted)),
                "sham_given_emission": reduce(ratio(sham, verified & emission)),
                "shuffled_raster_following": reduce(ratio(shuffle_follow, verified)),
                "following_minus_shuffled_raster": reduce(ratio(follows.astype(float) - shuffle_follow, verified)),
                "shuffled_raster_following_given_emission": reduce(ratio(shuffle_follow, verified & shuffle_emit)),
                "shuffled_raster_emission_events": int((verified & shuffle_emit).sum()),
            }
        for donor, row in record["transport"].items():
            source, target = np.array(row["source_teacher"]), np.array(row["recipient_teacher"])
            if donor == recipient:
                continue
            out = field(row["scores"], "answer_ids")
            discordant = source != target
            relative = (out == digits[target]).astype(float) - (out == digits[source])
            moved = out[:, shuffle]
            relative_shuffled = (moved == digits[target]).astype(float) - (moved == digits[source])
            result["swaps"][donor] = {"disagreement_images": int(discordant.sum()),
                                       "recipient_minus_source": reduce(ratio(relative, discordant)),
                                       "recipient_minus_source_given_emission": reduce(ratio(relative, discordant & np.isin(out, aliases))),
                                       "shuffled_recipient_minus_source": reduce(ratio(relative_shuffled, discordant)),
                                       "recipient_preference_minus_shuffled": reduce(ratio(relative - relative_shuffled, discordant)),
                                       "shuffled_recipient_minus_source_given_emission": reduce(
                                           ratio(relative_shuffled, discordant & np.isin(moved, aliases)))}
        output[category] = result
    return {"recipient": recipient, "arm": record["arm"], "domain": record["domain"], "by_category": output,
            "shuffle": {"seed": shuffle_seed, "row_map": shuffle.tolist(),
                        "scope": "Reindex per-image predictions within each fixed prompt and delay. "
                                 "Each trial contains one raster and is scored independently, so this is equivalent "
                                 "to reordering raster inputs while keeping target identities fixed."}}


def average_panels(rows):
    estimates = {}
    for metric in rows[0]:
        if not isinstance(rows[0][metric], np.ndarray):
            continue
        sample = [r[metric] for r in rows if np.isfinite(r[metric][0])]
        if sample:
            estimates[metric] = summary(np.mean(sample, axis=0)) | {"supported_cells": len(sample)}
        else:
            estimates[metric] = {"estimate": None, "ci95": None, "bootstrap_support": 0.0, "supported_cells": 0}
    return estimates


def panel(folder, domain, arm):
    """Preserve paired draws across the fixed recipients and donor assignments."""
    banks = read(PROTOCOL)["banks"]
    rows = []
    signature = None
    for bank in banks:
        path = folder / f"e8_{bank}_{domain}_{arm}.json"
        raw = read(path)
        if (raw["recipient"], raw["domain"], raw["arm"]) != (bank, domain, arm):
            raise ValueError(f"Unexpected recipient, domain or arm in {path}")
        if set(raw["transport"]) != set(banks):
            raise ValueError(f"Expected every donor for {bank}")
        current = (raw["ids"], raw["labels"], raw["manifest_sha256"],
                   list(raw["transport"][bank]["scores"]), raw.get("selective_checkpoint_sha256"))
        if signature is not None and current != signature:
            raise ValueError("Recipients use different E8 images, templates or donor edits")
        signature = current
        rows.append(report(path, reduce=lambda estimates: estimates))
    aggregated = {}
    for category in rows[0]["by_category"]:
        per_bank = [r["by_category"][category] for r in rows]
        pooled = average_panels(per_bank)
        pooled["switches"] = {
            shift: average_panels([r["switches"][shift] for r in per_bank]) |
            {"verified_images_per_bank": {bank: r["switches"][shift]["verified_images"]
                                          for bank, r in zip(banks, per_bank, strict=True)}}
            for shift in per_bank[0]["switches"]
        }
        comparisons = [donor for r in per_bank for donor in r["swaps"].values()]
        pooled["swaps"] = average_panels(comparisons) | {"off_diagonal_cells": len(comparisons)}
        for bank, r in zip(banks, per_bank, strict=True):
            pooled.setdefault("per_recipient", {})[bank] = {
                "mute_emission_change": summary(r["mute_emission_change"]),
                "switches": {k: {metric: summary(v) for metric, v in s.items() if isinstance(v, np.ndarray)}
                             for k, s in r["switches"].items()},
                "swaps": {k: {"disagreement_images": s["disagreement_images"],
                              "recipient_minus_source": summary(s["recipient_minus_source"])}
                          for k, s in r["swaps"].items()},
            }
        aggregated[category] = pooled
    return {"arm": arm, "domain": domain, "recipients": banks, "by_category": aggregated,
            "shuffled_raster_control": rows[0]["shuffle"],
            "aggregation": "Equal weight per recipient for diagonal metrics and per off-diagonal cell for "
                           "swaps. Use the same bootstrap image and template resamples across recipients. "
                           "Conditional estimates include only cells with positive support at the point estimate."}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("record", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--domain", choices=("optdigits", "mnist"))
    cli.add_argument("--arm", choices=("D2", "CF", "selective"))
    args = cli.parse_args()
    if bool(args.domain) != bool(args.arm):
        cli.error("Supply both --domain and --arm for the five-bank summary")
    results = panel(args.record, args.domain, args.arm) if args.domain else report(args.record)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
