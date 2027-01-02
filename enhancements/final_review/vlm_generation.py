"""Evaluate complete greedy Qwen answers under the frozen distributed intervention."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from vlm_distributed import DistributedProbe, fit_subspaces
from vlm_pilot import PROMPTS, change_output, cohort


PILOT_SHA256 = "7ec5960a517bbfb9f4a99bf2165dd3347994436415e388babb56d6be7cbf6104"
MAX_NEW_TOKENS = 24
ARMS = ("native", "different", "same", "random")
WORDS = dict(zip("zero one two three four five six seven eight nine".split(), range(10)))
NUMBERS = re.compile(r"\d+|\b(?:" + "|".join(WORDS) + r")\b", re.IGNORECASE)
QUESTIONS = (
    ("old_digit", PROMPTS["test"][0], None),
    ("old_digit", PROMPTS["test"][1], None),
    ("old_factual", PROMPTS["test"][2], "cow"),
    ("old_factual", PROMPTS["test"][3], "yellow"),
    ("new_digit", "What numeral has been drawn on the card? State the numeral.", None),
    ("new_digit", "Identify the digit in the center of the panel. A short answer is fine.", None),
    ("new_digit", "If you copied this handwritten symbol into a number field, what would you type?", None),
    ("new_factual", "Picture aside, what liquid freezes to make ice? Answer in one word.", "water"),
)


def extract_digit(text):
    found = set()
    for match in NUMBERS.finditer(text):
        value = match.group().lower()
        if value.isdecimal() and len(value) != 1:
            return None
        found.add(int(value) if value.isdecimal() else WORDS.get(value))
    return next(iter(found)) if len(found) == 1 else None


@contextmanager
def patch_prompt(block, positions, delta):
    if delta is None:
        yield
        return
    applied = False
    end = int(positions[-1])

    def patch(_module, _inputs, output):
        nonlocal applied
        if applied:
            return None
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] <= end:
            raise RuntimeError("Image positions missing from generation prefill")
        applied = True
        return change_output(output, positions, delta)

    handle = block.register_forward_hook(patch)
    try:
        yield
        if not applied:
            raise RuntimeError("Generation did not use the image intervention")
    finally:
        handle.remove()


@torch.inference_mode()
def generate(probe, encoded, layer, change=None):
    inputs, positions = encoded
    delta = change.reshape(len(positions), -1) if change is not None else None
    with patch_prompt(probe.layers[layer], positions, delta):
        answer = probe.model.generate(
            **inputs, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=MAX_NEW_TOKENS,
        )[0, inputs["input_ids"].shape[1]:].tolist()
    tokenizer = probe.processor.tokenizer
    eos = probe.model.generation_config.eos_token_id
    end_tokens = {eos} if isinstance(eos, int) else set(eos or [])
    completed = bool(answer) and (answer[-1] in end_tokens or len(answer) < MAX_NEW_TOKENS)
    text = tokenizer.decode(answer, skip_special_tokens=True).strip()
    first = tokenizer.decode(answer[:1]).strip().lower().strip(".")
    return {"text": text, "first": first, "tokens": answer, "completed": completed,
            "digit": extract_digit(text) if completed else None}


def factual_correct(answer, target):
    return answer["completed"] and answer["text"].strip().strip(".!?").casefold() == target


def summary(rows, ids, labels):
    rng = np.random.default_rng(62713)
    label = labels[ids]
    draws = np.concatenate([
        rng.choice(group, size=(10000, len(group)), replace=True)
        for digit in range(10) if (group := np.flatnonzero(label == digit)).size
    ], axis=1)
    by_prompt = {}
    for index, (category, question, target) in enumerate(QUESTIONS):
        selected = [row for row in rows if row["prompt"] == index]
        if [row["id"] for row in selected] != ids:
            raise ValueError("Prompt summaries need a common image order")
        info = {"category": category, "question": question, "arms": {}}
        for arm in ARMS:
            answers = [r["arms"][arm] for r in selected]
            info["arms"][arm] = {
                "accuracy": float(np.mean([factual_correct(a, target) if target
                                          else a["digit"] == r["label"]
                                          for a, r in zip(answers, selected, strict=True)])),
                "donor_following": None if target else float(np.mean([
                    a["digit"] == r["target_donor"] for a, r in zip(answers, selected, strict=True)
                ])),
                "digit_coverage": float(np.mean([a["digit"] is not None for a in answers])),
                "completed": int(sum(a["completed"] for a in answers)),
            }
        by_prompt[index] = info

    paired = {}
    for category in ("old_digit", "new_digit"):
        expected = [index for index, (kind, _, _) in enumerate(QUESTIONS) if kind == category]
        values = {}
        for arm in ARMS:
            values[arm] = np.asarray([
                [row["arms"][arm]["digit"] == row["target_donor"] for row in rows if row["prompt"] == index]
                for index in expected
            ]).mean(axis=0)
        different = values["different"]
        controls = [values[key] for key in ("same", "random")]
        difference = different[draws].mean(axis=1) - np.maximum(
            controls[0][draws].mean(axis=1), controls[1][draws].mean(axis=1),
        )
        paired[category] = {
            "donor_following": {key: float(row.mean()) for key, row in values.items()},
            "advantage_over_best_control": float(different.mean() - max(row.mean() for row in controls)),
            "ci95": np.quantile(difference, [0.025, 0.975]).tolist(),
        }
    return {"per_prompt": by_prompt, "fixed_prompt_panels": paired}


def main(args):
    start = time.perf_counter()
    captured = args.pilot.read_bytes()
    if hashlib.sha256(captured).hexdigest() != PILOT_SHA256:
        raise ValueError("The fixed first-token pilot changed")
    pilot = json.loads(captured)
    raw, labels, split = cohort(args.mnist)
    ids = split["test"].tolist()
    if ids != pilot["split_ids"]["test"] or split["fit"].tolist() != pilot["split_ids"]["fit"]:
        raise ValueError("Image panels differ from the first-token experiment")
    if args.checkpoint.name != Path(pilot["checkpoint"]).name:
        raise ValueError("Checkpoint revision differs from the frozen first-token run")
    probe = DistributedProbe(args.checkpoint, "cuda")
    layer = pilot["selected_layer"]
    probe.indexes = (layer,)
    basis = fit_subspaces(probe, raw, labels, split["fit"])[layer]
    clean = {i: probe.forward(probe.encode(raw[i], i, PROMPTS["test"][0]))[1][layer] for i in ids}
    by_class = {k: [i for i in ids if labels[i] == k] for k in range(10)}
    pilot_native = {(r["id"], r["prompt"]): r["native"] for r in pilot["test_rows"]}
    parity = Counter()
    rows = []
    rng = torch.Generator().manual_seed(72041)
    for index, (category, question, _) in enumerate(QUESTIONS):
        for i in ids:
            label = int(labels[i])
            order = by_class[label].index(i)
            target = (label + 3) % 10
            donors = {"different": by_class[target][order],
                      "same": by_class[label][(order + 1) % len(by_class[label])]}
            encoded = probe.encode(raw[i], i, question)
            _, trace = probe.forward(encoded)
            differences = {arm: basis @ (basis.T @ (clean[person] - trace[layer]))
                           for arm, person in donors.items()}
            random = torch.randn(differences["different"].shape, generator=rng)
            differences["random"] = torch.nn.functional.normalize(random, dim=0) * differences["different"].norm()
            answers = {arm: generate(probe, encoded, layer, differences.get(arm)) for arm in ARMS}
            if (i, index) in pilot_native:
                parity["native_agreement"] += int(answers["native"]["first"] == pilot_native[i, index])
                parity["native_trials"] += 1
            rows.append({"id": i, "label": label, "target_donor": target, "prompt": index,
                         "donors": donors, "arms": answers})
        print(f"Completed prompt {index + 1}/{len(QUESTIONS)} ({category}) in {time.perf_counter() - start:.1f}s",
              flush=True)
    result = {
        "pilot_sha256": PILOT_SHA256, "revision": args.checkpoint.name, "selected_layer": layer,
        "image_ids": ids, "max_new_tokens": MAX_NEW_TOKENS, "native_first_token_replay": dict(parity),
        "runtime_sec": time.perf_counter() - start, "rows": rows,
    } | summary(rows, ids, labels)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("mnist", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    main(parser.parse_args())
