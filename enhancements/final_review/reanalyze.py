"""Reanalyze archived E1 and E5–E8 records without running a model."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "enhancements/communication_extension"
RECEIPTS = CAMPAIGN / "review3/dec28_confirmation"
BANKS = ("60101", "60103", "60107", "60109", "60113")


def read(path):
    return json.loads(path.read_bytes())


def interval(data, weights):
    values = weights @ data / len(data)
    return {"estimate": float(np.mean(data)), "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def image_weights(labels):
    rng = np.random.default_rng(62713)
    out = np.zeros((10000, len(labels)))
    for label in np.unique(labels):
        ix = np.flatnonzero(labels == label)
        out[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(out))
    return out


def factorial():
    scores = {}
    for path in sorted(CAMPAIGN.glob("e1_*_600*.json")):
        row = read(path)
        name = row["host"]
        labels = np.array(row["labels"])
        layout = read(ROOT / "results/multimodal" / name / "layout.json")
        gold = np.array(layout["vocab"]["digit"])[labels]
        selected = row["heads"][str(row["registered_head"])]
        arms = {
            "native_native": row["baseline"]["native"],
            "forced_native": selected["forced_native_attention"],
            "native_projected": selected["native_mass_value_oracle"],
            "forced_projected": selected["forced_attention_with_value_oracle"],
        }
        hits = {}
        for key, value in arms.items():
            observed = (np.array(value["token_ids_by_delay"]) == gold).mean(0)
            np.testing.assert_allclose(observed.mean(), value["accuracy"], atol=1e-12)
            hits[key] = observed
        weights = image_weights(labels)
        interaction = hits["forced_projected"] - hits["forced_native"] - hits["native_projected"] + hits["native_native"]
        scores[f"{name}/{row['bank']}"] = {
            "selected_head": row["registered_head"],
            "images": len(labels),
            "delays": row["delays"],
            "arms": {key: interval(value, weights) for key, value in hits.items()},
            "interaction": interval(interaction, weights),
            "heads": {
                head: {
                    "projection_energy_fraction": 1 - stats["output_projection_loss"] ** 2,
                    "mean_image_attention": float(np.mean(stats["native_mass_by_delay"])),
                    "relative_end_to_end_l2_error": stats["heldout_end_to_end_loss"],
                    "permanent_accuracy": stats["permanent"]["accuracy"],
                }
                for head, stats in row["heads"].items()
            },
        }
    return scores


def identity_metrics(row):
    labels = np.array(row["labels"])
    gold = np.array(row["digits"])[labels]
    aliases = set(row["digit_aliases"])
    observed = np.array([
        item["answer_ids"] for key, item in row["raster"].items()
        if key.split("/")[0] in ("direct", "indirect")
    ])
    tokenizer = Tokenizer.from_file(str(ROOT / "assets/replication/tinystories/tokenizer.json"))
    token_to_digit = {
        str(label): [i for i in aliases if tokenizer.decode([i], skip_special_tokens=False).strip() == str(label)]
        for label in range(10)
    }
    counts = {}
    for label in np.unique(labels):
        sel = labels == label
        pred = observed[:, sel]
        emitted = np.isin(pred, list(aliases))
        correct = pred == gold[sel]
        counts[str(label)] = {
            "images": int(sel.sum()),
            "emission_events": int(emitted.sum()),
            "canonical_correct": int(correct.sum()),
            "trials": int(pred.size),
            "canonical_retrieval": float(correct.mean()),
        }
        counts[str(label)]["decoded_correct"] = int(np.isin(pred, token_to_digit[str(label)]).sum())
    n_emit = sum(row["emission_events"] for row in counts.values())
    n_correct = sum(row["canonical_correct"] for row in counts.values())
    n_trials = observed.size
    return {
        "class_table": counts,
        "digit_emission": n_emit / n_trials,
        "canonical_conditional_accuracy": n_correct / n_emit if n_emit else None,
        "canonical_retrieval_micro": n_correct / n_trials,
        "canonical_retrieval_macro": float(np.mean([r["canonical_retrieval"] for r in counts.values()])),
        "decoded_retrieval_micro": sum(r["decoded_correct"] for r in counts.values()) / n_trials,
    }


def digit_rates():
    result = {}
    for f in sorted(CAMPAIGN.glob("e5_*_optdigits_*.json")):
        row = read(f)
        result[f"{row['bank']}/{row['domain']}/{row['arm']}"] = identity_metrics(row)
    fixed = read(RECEIPTS / "e7_e8_bank_panel.json")["datasets"]
    for domain, panel in fixed.items():
        for bank, entry in panel["per_bank"].items():
            metrics = entry["metrics"]
            for arm in ("CF", "selective"):
                key = f"{bank}/{domain}/{arm}"
                emit = np.mean([
                    metrics[f"{cat}/full/digit_emission"][arm]["estimate"]
                    for cat in ("direct", "indirect")
                ])
                retrieve = metrics["identity/retrieval"][arm]["estimate"]
                result[key] = {
                    "digit_emission": float(emit),
                    "canonical_conditional_accuracy": retrieve / emit if emit else None,
                    "canonical_retrieval_micro": retrieve,
                }
    return result


def paired_class_accuracy():
    paths = {arm: CAMPAIGN / f"e5_60103_optdigits_{arm}.json"
             for arm in ("original_value", "counterfactual_value")}
    records = {arm: read(path) for arm, path in paths.items()}
    before = records["original_value"]
    labels = np.array(before["labels"])
    classes = np.unique(labels)
    gold = np.array(before["digits"])[labels]
    keys = [k for k in before["raster"] if k.startswith(("direct/", "indirect/"))]
    categories = ("direct", "indirect")
    ordered = [list(dict.fromkeys(k.rsplit("/", 1)[0] for k in keys if k.startswith(c + "/"))) for c in categories]
    family_weights = []
    image_draws = np.vstack([np.ones(len(labels)), image_weights(labels)])
    for i, category in enumerate(ordered, start=1):
        size = len(category)
        wf = np.random.default_rng(62713+i).multinomial(size, np.full(size, 1 / size), size=10000)
        family_weights.append(np.vstack([np.ones(size), wf]) / size)

    def compile(record):
        assert record["image_ids"] == before["image_ids"] and record["labels"] == before["labels"]
        pred = []
        for families, draws in zip(ordered, family_weights, strict=True):
            per_family = np.stack([
                (np.array([record["raster"][k]["answer_ids"] for k in keys if k.rsplit("/", 1)[0] == family]) == gold).mean(0)
                for family in families
            ])
            pred.append(draws @ per_family)
        success = np.mean(pred, axis=0) * image_draws
        draws = {str(cl): success[:, labels == cl].sum(1) / np.sum(labels == cl) for cl in classes}
        return draws | {"micro": success.sum(1) / len(labels), "macro": np.mean(list(draws.values()), axis=0)}

    def summarize(draws):
        return {key: {"estimate": float(v[0]), "ci95": np.quantile(v[1:], [0.025, 0.975]).tolist()}
                for key, v in draws.items()}

    arms = {arm: compile(record) for arm, record in records.items()}
    d2, cf = arms.values()
    return {arm: summarize(values) for arm, values in arms.items()} | {
        "CF_minus_D2": summarize({key: cf[key] - d2[key] for key in d2})}


def provenance():
    checksums = {}
    for line in (RECEIPTS / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = RECEIPTS / Path(name).name
        checksums[path.name] = sha256(path.read_bytes()).hexdigest()
        if checksums[path.name] != expected:
            raise ValueError(f"Confirmation hash mismatch: {path}")
    manifest = CAMPAIGN / "audit_mnist_gate_replay.json"
    digest = sha256(manifest.read_bytes()).hexdigest()
    if digest != manifest.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Manifest hash mismatch")
    audit = read(manifest)
    prior = read(CAMPAIGN / "locked_inputs.json")
    checks = {}
    for path in CAMPAIGN.glob("e5_*_optdigits_*.json"):
        entry = read(path)
        assert entry["hashes"]["locked_inputs"] == digest, path
        assert entry["image_ids"] == [row["id"] for row in audit["E5_optdigits"]], path
        checks[path.name] = "manifest digest and image IDs agree"
    return {
        "audited_manifest_sha256": digest,
        "archived_primary_e5_replays": checks,
        "confirmation_files_verified": checksums,
        "optdigits_class_counts": audit["E5_optdigits_support"],
        "mnist_class_counts": Counter(row["label"] for row in audit["MNIST"]["E5"]),
        "mnist_e5_removed": sorted({r["id"] for r in prior["MNIST"]["E5"]} - {r["id"] for r in audit["MNIST"]["E5"]}),
        "mnist_e5_added": sorted({r["id"] for r in audit["MNIST"]["E5"]} - {r["id"] for r in prior["MNIST"]["E5"]}),
    }


if __name__ == "__main__":
    result = {"factorial": factorial(), "digit_rates": digit_rates(),
              "optdigits_60103_paired_class_accuracy": paired_class_accuracy(), "provenance": provenance()}
    with Path(__file__).with_name("p0_archive.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
