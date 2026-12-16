"""Frozen question panels and sequence packing for the isolated investigation."""

import json
from pathlib import Path
import random

from arr_followup import image_sets, reference_indices
from inference import torch
from replication_inventory import digest
from visual_pilot import load_digits


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"
COHORT = HERE / "cohorts.json"
FAMILIES = ("identity", "parity", "comparison")
OPERATORS = ("identity", "even", "odd", "greater", "less")
SUFFIX = " Answer:"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def balanced(labels, n, seed, exclude=()):
    rng = random.Random(seed)
    excluded = set(map(int, exclude))
    return [rng.sample([i for i, label in enumerate(labels.tolist()) if label == digit and i not in excluded], n)
            for digit in range(10)]


def freeze():
    protocol = read(PROTOCOL)
    _, train = load_digits("optdigits.tra")
    _, test = load_digits("optdigits.tes")
    seeds = protocol["seeds"]
    excluded = torch.cat((reference_indices(train, 160), image_sets()["optdigits_writer_pool"][2])).tolist()
    development = balanced(train, 4, seeds["visual_development"], excluded)
    held = balanced(test, 12, seeds["visual_test"])
    derangement = list(range(1, 10)) + [0]
    random.Random(seeds["permutation"]).shuffle(derangement)
    while any(c == d for c, d in enumerate(derangement)):
        random.Random(seeds["permutation"] + sum(derangement[:3])).shuffle(derangement)
    plan = {"protocol_sha256": digest(PROTOCOL), "images": {"development": development, "heldout": held},
            "shuffled_class_blocks": derangement,
            "sources": {name: digest(Path("assets/vision")/name) for name in ("optdigits.tra", "optdigits.tes")}}
    write_once(COHORT, plan)
    print(f"Cohort frozen before editing: {digest(COHORT)}", flush=True)


def images(fold):
    plan = read(COHORT)
    if plan["protocol_sha256"] != digest(PROTOCOL):
        raise RuntimeError("Protocol changed after cohort freeze")
    source = "optdigits.tra" if fold == "development" else "optdigits.tes"
    if digest(Path("assets/vision")/source) != plan["sources"][source]:
        raise RuntimeError(f"Raster source changed: {source}")
    x, y = load_digits(source)
    rows = torch.tensor(plan["images"][fold]).flatten()
    return x[rows], y[rows]


def intended(op, digit, threshold):
    if op == 0:
        return digit
    if op == 1:
        return int(digit % 2 == 0)
    if op == 2:
        return int(digit % 2 != 0)
    return int(digit > threshold if op == 3 else digit < threshold)


def case_grid(labels, fold):
    protocol = read(PROTOCOL)
    rows = []
    if fold == "lexical":
        options = [(0, "What numeral is pictured?"), (1, "Does this number have even parity?"),
                   (3, "Is it above {k}?"), (4, "Is it below {k}?")]
    elif fold == "heldout":
        options = [(kind, forms) for kind, forms in enumerate(protocol["heldout"]["question_forms"])]
    else:
        options = list(enumerate(protocol["development"]["questions"]))
    for kind, forms in options:
        thresholds = (None,) if kind < 3 else (range(10) if fold == "development" else (3, 6))
        for threshold in thresholds:
            for i, digit in enumerate(labels.tolist()):
                form = forms[i % len(forms)] if isinstance(forms, list) else forms
                rows.append({"image": i, "kind": kind, "threshold": threshold, "text": form.format(k=threshold)+SUFFIX,
                             "target": intended(kind, digit, threshold), "digit": digit})
    return rows


def input_groups(host, rows, packed):
    """Build the same stock-tokenized question for all arms. Read position is always the final token."""
    by_question = {}
    for i, row in enumerate(rows):
        by_question.setdefault(row["text"], []).append(i)
    for question, indices in by_question.items():
        query = host.tokenizer(question, add_special_tokens=False).input_ids
        for selected in torch.tensor(indices).split(24):
            ids = torch.tensor(query).expand(len(selected), -1)
            if packed is None:
                yield selected, {"input_ids": ids}
            else:
                raster = packed[torch.tensor([rows[i]["image"] for i in selected.tolist()])]
                yield selected, {"inputs_embeds": torch.cat((raster, host.input(ids)), dim=1)}


if __name__ == "__main__":
    freeze()
