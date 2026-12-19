"""Pinned public data and deterministic cohorts for the next validation stage."""

import bz2
import gzip
import json
import random
import struct

from inference import torch
from capacity_pilot import mnist
from fetch_assets import ASSETS
from scope_data import Query
from scope_pilot import hash_file
from visual_pilot import load_digits, sample


DATA = ASSETS / "validation"
HASHES = {
    "en_ewt-ud-dev.conllu": "ebd876f58675824910a380e1c28145739856a0d595fc44851d577d0e7047f356",
    "intransitive.jsonl": "9af9f3f30c891cd21623922b62fd97685552b4ae94a6cfd5617a5f0cb0f731b3",
    "npi_present_1.jsonl": "9aa85dc5c2b0d85ea51f21db50d6d327ab5b45d1669e386d54b1360d3ac954af",
    "piqa-valid-labels.lst": "b4192dc3a2a0363d9d60ccf79800cbbe2f32ebb17726efdde6970e0b8131bceb",
    "piqa-valid.jsonl": "93503cc97c679e459b065c3d13e848282e44b2a25213985bed3e5d458abef72d",
    "train-images-idx3-ubyte.gz": "b840fa9d5cae9b895c00ad00c8a52b17ed56f78b3e3892b987805cec3793a791",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "usps.t.bz2": "a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e",
}


def verify_data():
    for name, expected in HASHES.items():
        if hash_file(DATA / name) != expected:
            raise ValueError(f"Data hash mismatch for {name}")


def text_cohort():
    records = (DATA / "en_ewt-ud-dev.conllu").read_text(encoding="utf-8").splitlines()
    distinct = sorted({line[9:] for line in records if line.startswith("# text = ") and len(line) > 18})
    # Exclude any literally shared sentences across the original EWT train/test splits.
    for origin in (ASSETS / "scope/en_ewt-ud-train.conllu", ASSETS / "retention/en_ewt-ud-test.conllu"):
        previous = {line[9:] for line in origin.read_text(encoding="utf-8").splitlines() if line.startswith("# text = ")}
        distinct = [sentence for sentence in distinct if sentence not in previous]
    return random.Random(704577).sample(distinct, 420)


def scope_cohort():
    rng = random.Random(959723)
    actions = ("copied the entry", "checked the gauge", "recorded the call", "read the telegram",
               "locked the storeroom", "closed the registry", "inspected the cable", "logged the warning")
    distractors = ("not False", "not not True", "False and False", "not False or not True")
    fillers = ("the first flag still reads", "the archived setting is", "the manual reports")
    records = []
    for frame in range(48):
        outer = f"Case {frame + 101}: the inspector {actions[frame % len(actions)]}."
        outer += " The other column read " + distractors[frame % len(distractors)] + "."
        for depth in rng.sample(range(10), 6):
            for atom in ("True", "False"):
                if frame % 3 == 0:
                    inner = "not " * depth + atom
                elif frame % 3 == 1:
                    inner = "It is not the case that " * depth + atom
                else:
                    inner = ("not " + fillers[frame % len(fillers)] + " ") * depth + atom
                false = int(atom == "False")
                records.append(Query(outer, inner, (depth + false) % 2 == 0,
                                     f"v2:{frame}", depth, frame % 4, false))
    return records


def mnist_source(train=False):
    folder = DATA if train else ASSETS / "vision/mnist"
    key = "train" if train else "t10k"
    images = gzip.decompress((folder / f"{key}-images-idx3-ubyte.gz").read_bytes())
    labels = gzip.decompress((folder / f"{key}-labels-idx1-ubyte.gz").read_bytes())
    n = 60000 if train else 10000
    if struct.unpack_from(">4I", images) != (2051, n, 28, 28) or struct.unpack_from(">2I", labels) != (2049, n):
        raise ValueError("Unexpected MNIST IDX header")
    data = torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8).view(n, 1, 28, 28)
    label = torch.frombuffer(bytearray(labels[8:]), dtype=torch.uint8).long()
    return data, label


def reduced(raster):
    return torch.nn.functional.adaptive_avg_pool2d(raster.float(), (8, 8)).flatten(1) / 255


def digit_cohorts():
    raster, labels = mnist_source()
    _, _, excluded = mnist(40)
    indices = sample(labels, 50, 258296, excluded)
    output = {"mnist": (reduced(raster[indices]), labels[indices], indices)}
    raster, labels = [], []
    lines = bz2.decompress((DATA / "usps.t.bz2").read_bytes()).decode("ascii").splitlines()
    for line in lines:
        label, *pixels = line.split()
        labels.append(int(label) - 1)
        values = [float(item.split(":", 1)[1]) for item in pixels]
        if len(values) != 256:
            raise ValueError("Incomplete USPS raster")
        raster.append(values)
    labels = torch.tensor(labels)
    indices = sample(labels, 50, 90717)
    raster = (torch.tensor(raster)[indices].view(-1, 1, 16, 16) + 1) * 127.5
    output["usps"] = reduced(raster), labels[indices], indices
    clean, label = load_digits("optdigits.tes")
    ids = sample(label, 40, 190643)
    # Fresh affine perturbations of known benchmark source images, not a fresh writer split.
    affine = torch.tensor([[[0.92, 0.12, 0.19], [-0.08, 1.0, -0.14]]]).expand(len(ids), -1, -1)
    images = clean[ids].reshape(-1, 1, 8, 8)
    grid = torch.nn.functional.affine_grid(affine, images.shape, align_corners=False)
    transformed = torch.nn.functional.grid_sample(images, grid, align_corners=False).flatten(1)
    output["affine_optdigits"] = transformed, label[ids], ids
    return output


def language_cohorts():
    cohorts = {}
    for name in ("intransitive", "npi_present_1"):
        records = list(map(json.loads, (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()))
        ids = random.Random(60301).sample(range(len(records)), 320)
        cohorts[name] = [(records[i]["sentence_good"], records[i]["sentence_bad"], str(i)) for i in ids]
    examples = list(map(json.loads, (DATA / "piqa-valid.jsonl").read_text(encoding="utf-8").splitlines()))
    answers = list(map(int, (DATA / "piqa-valid-labels.lst").read_text(encoding="utf-8").splitlines()))
    if len(answers) != len(examples):
        raise ValueError("PIQA examples and labels are misaligned")
    ids = random.Random(184208).sample(range(len(examples)), 320)
    pairs = []
    for i in ids:
        row = examples[i]
        prompts = [f"Goal: {row['goal']}\nSolution: {row[f'sol{number}']}" for number in (1, 2)]
        pairs.append((prompts[answers[i]], prompts[1 - answers[i]], str(i)))
    cohorts["piqa"] = pairs
    return cohorts
