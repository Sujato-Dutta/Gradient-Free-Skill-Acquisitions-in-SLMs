"""Disjoint evaluation cohorts for the four-family replication."""

import bz2
import json
import random
import re
from pathlib import Path

from inference import torch
from capacity_pilot import mnist
from capacity_repair import training_replay
from fetch_assets import ASSETS
from gate_round import cohorts as earlier_gate_text
from validation import read
from validation_data import DATA, digit_cohorts, language_cohorts, mnist_source, reduced, text_cohort
from validation_tangent import remaining_digits
from visual_pilot import load_digits, sample


ROOT = Path("assets/replication")


def reference_indices(labels, count):
    base = torch.tensor(read(Path("results/vision/pilot.json"))["gallery_indices"])
    if count > 80:
        return torch.cat((base, sample(labels, (count - 80) // 10, 1122088, base)))
    return torch.cat([base[labels[base] == i][:count // 10] for i in range(10)])


def texts():
    def rows(path):
        return {line[9:] for line in path.read_text(encoding="utf-8").splitlines()
                if line.startswith("# text = ") and 35 <= len(line[9:]) < 310}
    training = rows(ASSETS / "scope/en_ewt-ud-train.conllu")
    excluded = set(training_replay())
    fitting = random.Random(913057).sample(sorted(training - excluded), 116)
    seen = set(text_cohort()) | set(sum(earlier_gate_text(), [])) | training
    candidates = sorted(rows(DATA / "en_ewt-ud-dev.conllu") - seen)
    holdout = random.Random(913059).sample(candidates, 120)
    return fitting[:76], fitting[76:], holdout


def grammar():
    pairs = {}
    for name in ("determiner_noun_agreement_1", "existential_there_quantifiers_1"):
        path = ROOT / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        indices = random.Random(44176).sample(range(len(rows)), 48)
        pairs[name] = [(rows[i]["sentence_good"], rows[i]["sentence_bad"], str(i)) for i in indices]
    items = [json.loads(line) for line in (DATA / "piqa-valid.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = [int(line) for line in (DATA / "piqa-valid-labels.lst").read_text(encoding="utf-8").splitlines()]
    previous = {int(row[-1]) for row in language_cohorts()["piqa"]}
    selected = random.Random(823853).sample([i for i in range(len(items)) if i not in previous], 48)
    pairs["piqa"] = []
    for i in selected:
        row = items[i]
        completions = [f"Goal: {row['goal']}\nSolution: {row[f'sol{j}']}" for j in (1, 2)]
        pairs["piqa"].append((completions[labels[i]], completions[1 - labels[i]], str(i)))
    return pairs


def image_sets():
    earlier = digit_cohorts()
    more = remaining_digits()
    images, targets = mnist_source()
    old_predicate = torch.tensor(read(Path("results/validation/predicate_followup.json"))["image_ids"])
    excluded = torch.cat((mnist(40)[2], earlier["mnist"][2], more["mnist_new"][2], old_predicate))
    gate_test = sample(targets, 10, 67719, excluded)
    mnist_ids = sample(targets, 12, 1122009, torch.cat((excluded, gate_test)))
    data = {"mnist": (reduced(images[mnist_ids]), targets[mnist_ids], mnist_ids)}
    digit_rows = [row.split() for row in bz2.decompress((DATA / "usps.t.bz2").read_bytes()).decode("ascii").splitlines()]
    labels = torch.tensor([int(row[0]) - 1 for row in digit_rows])
    ids = sample(labels, 10, 1122011, torch.cat((earlier["usps"][2], more["usps_new"][2])))
    pixels = torch.tensor([[float(value.split(":", 1)[1]) for value in digit_rows[i][1:]] for i in ids.tolist()])
    data["usps"] = reduced((pixels.reshape(-1, 1, 16, 16) + 1) * 127.5), labels[ids], ids
    train, labels = load_digits("optdigits.tra")
    bank = torch.tensor(read(Path("results/vision/pilot.json"))["gallery_indices"])
    mixed = torch.tensor(read(Path("results/validation/vision_extension.json"))["mixed_bank"]["optdigits_train_ids"])
    dev = sample(labels, 9, 178913, torch.cat((bank, sample(labels, 5, 252, bank))))
    guards = sample(labels, 8, 24812, torch.cat((bank, dev)))
    used = torch.cat((reference_indices(labels, 160), mixed, dev, guards, sample(labels, 12, 41136, bank)))
    ids = sample(labels, 18, 1122013, used)
    data["optdigits_writer_pool"] = train[ids], labels[ids], ids
    return data


def scope_rows(extended=False):
    rng = random.Random(7717 if extended else 7719)
    result = []
    for family in range(16):
        depths = rng.sample(range(10, 17) if extended else range(10), 6)
        for count in depths:
            for false in (False, True):
                preamble = f"On order {8390 + family}, the archive marked {'not ' * (family % 3)}False."
                if family % 2:
                    assertion = ("It is not the case that " * count) + ("False" if false else "True")
                else:
                    assertion = ("not " * count) + ("False" if false else "True")
                result.append((f"<< {preamble} @@ {assertion} ::", int((count + false) % 2 == 0)))
    return result


def pack_scope(scope, sentences, amplitude):
    axes = scope.event
    packed = torch.zeros((len(sentences), 128), dtype=torch.float64)
    for i, text in enumerate(sentences):
        stream = re.findall(r"@@|\b(?:not|false)\b", text.lower())
        if len(stream) > axes.shape[1] or stream.count("@@") != 1:
            raise ValueError("Scope input exceeds the compiled format")
        for position, symbol in enumerate(stream):
            packed[i] += (scope.boundary if symbol == "@@" else axes)[:, position]
    packed += scope.witness
    packed = torch.nn.functional.normalize(packed, dim=1) + 0.65 * scope.mode
    return (amplitude * packed.float()).unsqueeze(1)


def dot_sets():
    rng = torch.Generator().manual_seed(1122033)
    uniform = 2 * torch.rand((240, 6), generator=rng, dtype=torch.float64) - 1
    corners = (0.7 + 0.3 * torch.rand((120, 6), generator=rng, dtype=torch.float64)) * (
        2 * torch.randint(0, 2, (120, 6), generator=rng).double() - 1)
    return {"uniform": uniform, "corners": corners}
