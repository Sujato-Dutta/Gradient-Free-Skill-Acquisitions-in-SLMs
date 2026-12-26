"""Estimate paired effects of counterfactual calibration at matched settings."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_causal_transitions import paired_ratio
from summarize_low_gain import HERE, ROOT, digest, read


def compare(folder):
    p = read(HERE / "class_transport_protocol.json")
    draws = np.random.default_rng(62203).integers(0, 20, (10000, 10, 20))
    digits = np.asarray(read(ROOT / "results/multimodal/tinystories/layout.json")["vocab"]["digit"])
    ids = read(HERE / "placement_cohorts.json")["digit_roles"]["pilot"]
    truth = np.loadtxt(ROOT / "assets/vision/optdigits.tra", delimiter=",", usecols=(64,), dtype=int)[ids]
    if not np.array_equal(truth, np.repeat(np.arange(10), 20)):
        raise ValueError("Expected class-balanced pilot data in frozen order")

    def interval(differences, eligible):
        return paired_ratio(np.where(eligible, differences, 0).sum(axis=0),
                            np.broadcast_to(eligible, differences.shape).sum(axis=0), draws)

    def causal_mask(row, shift):
        teacher = np.asarray(row["teacher"])
        new = (teacher + int(shift)) % len(digits)
        values = row["shifts"][shift]
        eligible = ((row["local_ids"] == digits[teacher]) & (values["permuted_teacher"] == new)
                    & (values["permuted_local_ids"] == digits[new]))
        follows = np.asarray(values["permuted_token_ids"]) == digits[new]
        return follows, eligible

    records = []
    for bank in p["banks"]:
        for alpha in p["alphas"]:
            files = [folder / f"{bank}-{arm}-{alpha:g}.json" for arm in ("identity", "counterfactual")]
            old, new = [read(path)["trials"] for path in files]
            for a, b in zip(old, new, strict=True):
                if a["gain"] != b["gain"] or a["causal"]["teacher"] != b["causal"]["teacher"]:
                    raise ValueError("The compared arms are not paired on installed decisions")
                gold = digits[truth]
                correct = [np.asarray(r["suffix"]["image"]["top_ids"]).reshape(-1, len(truth)) == gold for r in (a, b)]
                retrieval = interval(correct[1].astype(int) - correct[0], np.ones_like(gold, dtype=bool))
                causal = {}
                for shift in a["causal"]["shifts"]:
                    (orig, mask_orig), (edited, mask_edited) = [causal_mask(r["causal"], shift) for r in (a, b)]
                    causal[shift] = interval(edited.astype(int) - orig, mask_orig & mask_edited)
                records.append({"bank": bank, "alpha": alpha, "gain": a["gain"],
                                "identity_sha256": digest(files[0]), "counterfactual_sha256": digest(files[1]),
                                "paired_retrieval_gain": retrieval, "paired_following_gain": causal,
                                "retention_upper": {arm: max(v["ci95"][1] for v in row["retention"].values())
                                                    for arm, row in zip(("identity", "counterfactual"), (a, b), strict=True)}})
    return {"scope": "Development only. Intervals are marginal paired estimates and do not adjust for grid comparisons.",
            "unit": "Image within true digit, holding all five delays together. Causal gains condition on switches verified in both arms.",
            "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.folder)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
