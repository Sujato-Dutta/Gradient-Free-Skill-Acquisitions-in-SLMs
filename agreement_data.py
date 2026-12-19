"""Controlled counterfactuals and public benchmark inputs."""

import json
import random
import re
from dataclasses import dataclass

from fetch_assets import ASSETS


@dataclass(frozen=True)
class Pair:
    prefix: str
    good: str
    bad: str
    group: str
    subject: int = -1
    distractor: int = -1
    subject_number: int = -1
    distractor_number: int = -1


LEXICONS = {
    "calibration": "doctor nurse farmer teacher sailor lawyer pilot driver athlete singer painter writer banker waiter miner dancer tailor guard hunter chef".split(),
    "development": "captain officer tourist actor artist mechanic plumber clerk architect baker dentist".split(),
    "test": "ranger student robber editor porter inspector delegate journalist senator engineer merchant worker analyst".split(),
    "irregular": [("child", "children"), ("man", "men"), ("woman", "women"), ("person", "people"),
                  ("mouse", "mice"), ("goose", "geese"), ("ox", "oxen"), ("tooth", "teeth"),
                  ("foot", "feet"), ("policeman", "policemen"), ("workman", "workmen"), ("fireman", "firemen")],
}
FRAMES = {
    "calibration": ("The {s} near the {a} reportedly", "The {s} beside the {a} usually",
                    "The {s} around the {a} often"),
    "development": ("The {s} behind the {a} probably", "The {s} with the {a} normally"),
    "test_pp": ("The {s} among the {a} certainly", "The {s} across from the {a} apparently"),
    "ood_rc": ("The {s} that the {a} contacted yesterday", "The {s} that the {a} had followed quietly"),
    "ood_fronted": ("Near the {a}, the {s} reportedly", "Beside the {a}, the {s} usually"),
    "ood_long": ("The {s} in the spacious and unusually quiet room beside the {a} reportedly",
                 "The {s} down the narrow, winding passage past the {a} apparently"),
}


def forms(lexicon):
    return [(word, word + "s") if isinstance(word, str) else word for word in LEXICONS[lexicon]]


def controlled(split, groups, verb_pairs):
    seed = {"calibration": 41, "development": 42, "test_pp": 43,
            "ood_rc": 44, "ood_fronted": 45, "ood_long": 46, "ood_irregular": 47}[split]
    rng = random.Random(seed)
    if split in ("calibration", "development"):
        lexicon = split
    else:
        lexicon = "irregular" if split == "ood_irregular" else "test"
    frames = FRAMES["test_pp" if split == "ood_irregular" else split]
    nouns = forms(lexicon)
    seen = set()
    pairs = []
    for group in range(groups):
        while True:
            subject, attractor = rng.sample(nouns, 2)
            if (subject, attractor) not in seen:
                seen.add((subject, attractor))
                break
        whole_frame = frames[group % len(frames)]
        verbs = verb_pairs[group % len(verb_pairs)]
        for sn in range(2):
            for an in range(2):
                sentence = whole_frame.format(s=subject[sn], a=attractor[an])
                pairs.append(Pair(sentence, verbs[sn], verbs[1 - sn], f"{split}:{group}",
                                  re.search(rf"\b{subject[sn]}\b", sentence).end() - 1,
                                  re.search(rf"\b{attractor[an]}\b", sentence).end() - 1,
                                  sn, an))
    return pairs


def blimp_prefix(name):
    rows = (ASSETS / "blimp" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    records = map(json.loads, rows)
    return [Pair(row["one_prefix_prefix"], row["one_prefix_word_good"],
                 row["one_prefix_word_bad"], row["pairID"])
            for row in records if row["one_prefix_method"]]


def blimp_sentence(name):
    rows = (ASSETS / "blimp" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [(row["sentence_good"], row["sentence_bad"], row["pairID"]) for row in map(json.loads, rows)]


def syntaxgym(name):
    path = ASSETS / "syntaxgym" / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    region = next(int(number) for number, label in data["region_meta"].items() if label == "matrix_v")
    pairs = []
    for item in data["items"]:
        conditions = {}
        for condition in item["conditions"]:
            words = {part["region_number"]: part["content"] for part in condition["regions"]}
            prefix = " ".join(words[position] for position in sorted(words) if position < region and words[position])
            conditions[condition["condition_name"]] = (prefix, words[region])
        for name, (prefix, verb) in conditions.items():
            if "match" in name and "mismatch" not in name:
                other = conditions[name.replace("match", "mismatch")]
                if prefix != other[0]:
                    raise ValueError((name, prefix, other))
                pairs.append(Pair(prefix, verb, other[1], str(item["item_number"])))
    if not pairs:
        raise ValueError(f"No match/mismatch conditions in {path}")
    return pairs
