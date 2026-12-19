"""Frozen non-digit visual cohorts and language retention data."""

import gzip
import hashlib
import random
import struct

from inference import torch

from gate_round import cohorts as gate_cohorts
from multimodal_hosts import ROOT
from replication_data import grammar, texts
from validation_data import DATA, reduced, text_cohort


GARMENTS = {1: (" pants", "pants"), 4: (" coat", "coat"), 7: (" shoe", "shoe"), 8: (" bag", "bag")}
PROMPTS = ("Once upon a time, a small bird", "The little girl opened the door and",
           "Sam wanted to share the toy, so he", "The report describes how the",
           "After working on the problem for several hours,", "The best way to prepare for the trip is to")
FASHION_MD5 = {"train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
               "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
               "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
               "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310"}


def read_fashion(name):
    path = ROOT / "fashion" / name
    for candidate in (path, path.with_suffix(".gz.s3")):
        if candidate.exists():
            payload = candidate.read_bytes()
            if hashlib.md5(payload, usedforsecurity=False).hexdigest() == FASHION_MD5[name]:
                return gzip.decompress(payload)
    raise FileNotFoundError(f"No verified Fashion-MNIST file for {name}")


def fashion(split):
    image = read_fashion(f"{split}-images-idx3-ubyte.gz")
    label = read_fashion(f"{split}-labels-idx1-ubyte.gz")
    count = 60000 if split == "train" else 10000
    if struct.unpack_from(">4I", image) != (2051, count, 28, 28) or struct.unpack_from(">2I", label) != (2049, count):
        raise ValueError("Invalid Fashion-MNIST headers")
    return (torch.frombuffer(bytearray(image[16:]), dtype=torch.uint8).reshape(count, 1, 28, 28),
            torch.frombuffer(bytearray(label[8:]), dtype=torch.uint8).long())


def class_indices(target, per_class, seed):
    rng = torch.Generator().manual_seed(seed)
    return torch.stack([indices[torch.randperm(len(indices), generator=rng)[:per_class]]
                        for key in GARMENTS for indices in [(target == key).nonzero().flatten()]])


def garment_cohorts():
    train, train_label = fashion("train")
    test, test_label = fashion("t10k")
    fixed_train = class_indices(train_label, 80, 16295)
    fixed_test = class_indices(test_label, 64, 16297)
    reference_pixels = reduced(train[fixed_train[:, :64].flatten()])
    prototypes = torch.nn.functional.normalize(reference_pixels, dim=1).reshape(4, 8, 8, 64).mean(dim=2)
    prototypes = torch.nn.functional.normalize(prototypes.reshape(-1, 64), dim=1)
    protected = reduced(train[fixed_train[:, 64:].flatten()])
    raw = reduced(test[fixed_test.flatten()])
    shifted = torch.zeros_like(raw.reshape(-1, 8, 8))
    shifted[::2, :, 1:] = raw.reshape(-1, 8, 8)[::2, :, :-1]
    shifted[1::2, :, :-1] = raw.reshape(-1, 8, 8)[1::2, :, 1:]
    scrambled = raw[:, torch.randperm(64, generator=torch.Generator().manual_seed(16299))]
    return prototypes, protected, {"clean": raw, "translated": shifted.flatten(1), "spatial_shuffle": scrambled}, fixed_train, fixed_test


def retention_data():
    calibration, old_probe, previous = texts()
    excluded = set(previous) | set(text_cohort()) | set(sum(gate_cohorts(), []))
    rows = sorted({line[9:] for line in (DATA / "en_ewt-ud-dev.conllu").read_text(encoding="utf-8").splitlines()
                   if line.startswith("# text = ") and 35 <= len(line[9:]) < 260 and line[9:] not in excluded})
    heldout = random.Random(16301).sample(rows, 160)
    if set(heldout) & (set(calibration) | set(old_probe)):
        raise ValueError("Calibration and retention cohorts overlap")
    return calibration, heldout, grammar()
