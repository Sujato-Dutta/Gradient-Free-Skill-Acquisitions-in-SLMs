"""Report E2 access changes relative to matched value-only checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cpu_frozen_contexts import digit_aliases
from e6_summary import read, summary, weights
from transformers import AutoTokenizer


DESIGN = Path(__file__).with_name("e2_access_design.json")


def paired(active, native, gold, aliases, draw):
    groups = {}
    for name in ("identity", "factual", "ignore", "distractor", "all_unrelated"):
        keys = [k for k in native if (k.startswith(name + "/") or
                                      (name == "all_unrelated" and not k.startswith("identity/")))]
        top_active, top_native = (np.array([rows[k]["top_ids"] for k in keys]) for rows in (active, native))
        by_name = {"digit_emission_pp": summary(draw @ (
            np.isin(top_active, aliases).mean(0) - np.isin(top_native, aliases).mean(0)) * 100)}
        if name == "identity":
            by_name["retrieval_pp"] = summary(draw @ (
                (top_active == gold).mean(0) - (top_native == gold).mean(0)) * 100)
        else:
            n = [native[k]["continuation_tokens"] for k in keys]
            diffs = np.array([active[k]["nll"] for k in keys]) - np.array([native[k]["nll"] for k in keys])
            by_name["continuation_nll"] = summary(draw @ np.average(diffs, weights=n, axis=0))
        delays = sorted({int(k.split("/")[-1]) for k in keys})
        by_name["image_attention_mass_pp_by_delay_and_head"] = {}
        for delay in delays:
            chosen = [key for key in keys if key.endswith(f"/{delay}")]
            a, b = (np.array([arm[k]["native_image_mass_by_head"] for k in chosen]).mean(0)
                    for arm in (active, native))
            diff = draw @ (a - b) * 100
            by_name["image_attention_mass_pp_by_delay_and_head"][str(delay)] = [
                summary(diff[:, head]) for head in range(diff.shape[1])
            ]
        groups[name] = by_name
    return groups


def summarize(folder):
    spec = read(DESIGN)
    design_hash = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    tokenizer_path = Path("assets/replication/babyllama")
    tokenizer_file = tokenizer_path / "tokenizer.json"
    aliases = None
    records = {}
    for bank in spec["banks"]:
        path = folder / f"e2_access_{bank}.json"
        if not path.exists():
            continue
        rep = read(path)
        if rep["bank"] != bank or rep["design_sha256"] != design_hash:
            raise ValueError(f"Unexpected E2 access result in {path}")
        if hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() != rep["checkpoint"]["tokenizer_sha256"]:
            raise ValueError("BabyLlama tokenizer differs from the run")
        if aliases is None:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)
            aliases = digit_aliases(SimpleNamespace(tokenizer=tokenizer)).numpy()
        labels = np.array(rep["labels"])
        bootstrap = spec["bootstrap"]
        draw = weights(np.random.default_rng(bootstrap["seed"]), bootstrap["draws"],
                       [np.flatnonzero(labels == digit) for digit in sorted(set(labels))])
        draw /= draw.sum(axis=1, keepdims=True)
        gold = np.array(rep["gold_token_ids"])
        arms = rep["arms"]
        contrasts = {}
        for name, arm in arms.items():
            if not name.startswith(("permanent_qk_fitted_values/", "multi_head_qkv/")):
                continue
            _, n_heads, _, gain = name.split("/")
            ref = f"native_attention_fitted_values/{gain}" if n_heads == "1" else f"multi_head_v/{n_heads}/{gain}"
            if arms[ref]["heads"] != arm["heads"]:
                raise ValueError("Access and value-only comparisons use different heads")
            contrasts[name] = {"comparator": ref, "permanent_minus_value_only": paired(
                arm["raw"], arms[ref]["raw"], gold, aliases, draw)}
        records[bank] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "contrasts": contrasts, "paired_forcing": rep["paired_forcing"],
                         "eligible_weight_edits": rep["eligible_weight_edits"]}
    common = None
    if len(records) == len(spec["banks"]):
        common = sorted(set.intersection(*(set(v["eligible_weight_edits"]) for v in records.values())))
    return {"design_sha256": design_hash, "banks": records, "eligible_on_both_banks": common}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    report = summarize(args.records)
    if not report["banks"]:
        raise SystemExit("No completed access records")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
