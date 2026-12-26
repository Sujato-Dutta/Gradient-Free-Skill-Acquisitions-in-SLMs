"""Summarize the sealed-development gain sweep with paired image intervals."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(folder):
    protocol_path = HERE / "low_gain_protocol.json"
    protocol = read(protocol_path)
    repair = read(HERE / "repair_protocol.json")
    cohorts_path = HERE / "placement_cohorts.json"
    cohorts = read(cohorts_path)
    ids = cohorts["digit_roles"]["pilot"]
    label_path = ROOT / "assets/vision/optdigits.tra"
    if digest(label_path) != cohorts["optdigits_train_sha256"]:
        raise ValueError("OptDigits training file changed")
    labels = np.loadtxt(label_path, delimiter=",", usecols=(64,), dtype=int)[ids]
    if not np.array_equal(labels, np.repeat(np.arange(10), 20)):
        raise ValueError("The bootstrap assumes the frozen class-balanced pilot order")
    layout = read(ROOT / "results/multimodal/tinystories/layout.json")
    digits = np.asarray(layout["vocab"]["digit"])
    gold = digits[labels]
    rng = np.random.default_rng(60341)
    draws = rng.integers(0, 20, (10_000, 10, 20))
    classes = np.arange(10)[None, :, None]
    conditions = ("image", "shuffled", "text_only")

    def measure(values):
        by_class = values.reshape(10, 20)
        draws_mean = by_class[classes, draws].mean(axis=(1, 2))
        return {"point": float(by_class.mean()), "ci95": np.quantile(draws_mean, [0.025, 0.975]).tolist()}

    banks = {}
    for bank in protocol["banks"]:
        path = folder / f"tinystories-{bank}.json"
        run = read(path)
        if (run["protocol_sha256"] != digest(protocol_path) or run["cohort_sha256"] != digest(cohorts_path)
                or run["bank"] != bank or run["host"] != protocol["host"] or run["execution"]["intra_op"] != 2):
            raise ValueError(f"Run provenance mismatch for {path}")
        if [trial["config"]["gain"] for trial in run["trials"]] != protocol["gains"]:
            raise ValueError("Unexpected gains or execution order")
        rows = []
        for trial in run["trials"]:
            rates = {}
            for condition in conditions:
                tokens = np.asarray(trial["suffix"][condition]["top_ids"]).reshape(len(repair["screen_delays"]), len(ids))
                rates[condition] = (tokens == gold[None, :]).mean(axis=0)
            for key, reported in (("image", trial["accuracy"]), ("shuffled", trial["accuracy"] - trial["gap"])):
                if not np.isclose(rates[key].mean(), reported):
                    raise ValueError(f"Recomputed {key} accuracy disagrees with the run")
            thresholds = repair["screen"]
            per_corpus = trial["retention"]
            expected = {"accuracy": trial["accuracy"] >= thresholds["accuracy"],
                        "shuffled_gap": trial["gap"] >= thresholds["shuffled_gap"],
                        "local_skills": max(trial["local_loss"].values()) <= thresholds["local_maximum_loss"],
                        "text_retention": max(r["ppl_ratio"] for r in per_corpus.values()) <= thresholds["ppl_ratio"]}
            if trial["checks"] != expected or trial["passed"] != all(expected.values()):
                raise ValueError("Recorded screen does not match the frozen thresholds")
            rows.append({"gain": trial["config"]["gain"], **{name: measure(rate) for name, rate in rates.items()},
                         "paired_shuffled_gap": measure(rates["image"] - rates["shuffled"]),
                         "retention": per_corpus, "local_loss": trial["local_loss"], "checks": expected,
                         "edit_frobenius_norm": trial["config"]["edit_frobenius_norm"], "passed": trial["passed"]})
        banks[bank] = {"file_sha256": digest(path), "trials": rows}
    common = [gain for idx, gain in enumerate(protocol["gains"])
              if all(bank["trials"][idx]["passed"] for bank in banks.values())]
    scores = {gain: min(next(row["image"]["point"] for row in bank["trials"] if row["gain"] == gain)
                        for bank in banks.values()) for gain in common}
    selected = max(common, key=lambda g: (scores[g], -g), default=None)
    return {"protocol_sha256": digest(protocol_path), "n_images_per_bank": len(ids), "delays": repair["screen_delays"],
            "bootstrap": {"seed": 60341, "draws": 10_000, "unit": "image within true digit, all delays paired"},
            "passing_gains_on_both_banks": common, "selected_gain": selected, "banks": banks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    args = parser.parse_args()
    report = summarize(args.run_folder)
    destination = args.run_folder / "summary.json"
    encoded = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if destination.exists():
        if destination.read_bytes() != encoded:
            raise ValueError("Existing summary differs from the verified records")
    else:
        with destination.open("xb") as stream:
            stream.write(encoded)
    print(f"Common passing gains: {report['passing_gains_on_both_banks']}, selected: {report['selected_gain']}")
