"""Frozen evaluation splits for delimiter-scoped Boolean negation."""

import json
import random
from dataclasses import dataclass

from fetch_assets import ASSETS, EWT_REVISION, fetch


BOUNDS = (" <<", " @@", " ::")
BBH_REVISION = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
SCONE_REVISION = "b02532a2f4185c6118a57a148455e0750592d8c8"
FILES = (
    ("scope/boolean_expressions.json", f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{BBH_REVISION}/bbh/boolean_expressions.json"),
    ("scope/en_ewt-ud-train.conllu", f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/{EWT_REVISION}/en_ewt-ud-train.conllu"),
)


@dataclass(frozen=True)
class Query:
    outside: str
    inside: str
    truth: bool
    group: str
    depth: int
    outside_events: int = 0
    false_atom: int = 0
    marked: bool = True

    def text(self, prompt=None):
        if not self.marked:
            return f"{self.inside.strip()}"
        preamble = f" {self.outside.strip()}" if self.outside else ""
        demos = f" {prompt}" if prompt else ""
        return f" <<{demos}{preamble} @@ {self.inside.strip()} ::"


def examples():
    return " ".join((
        "@@ True :: True", "@@ not True :: False", "@@ False :: False", "@@ not False :: True",
        "@@ not not True :: True", "@@ not not False :: False",
        "Historical note: not False. @@ not not not True :: False",
        "Earlier example: True. @@ not not not False :: True",
    ))


def render(depth, atom, frame, padding):
    if frame == "symbolic":
        return " ( " * (depth % 3) + "not " * depth + atom + " )" * (depth % 3)
    if frame == "embedded":
        return "It is not the case that " * depth + "the stored flag is " + atom
    if frame == "spaced":
        return (("not " + padding + " ") * depth) + "finally " + atom
    if frame == "bare":
        return "not " * depth + atom
    raise ValueError(frame)


def generated():
    config = {
        "dev": (101, (0, 1, 2, 3), 8, ("bare", "symbolic"), (0, 1)),
        "new_depths": (102, (4, 5, 6, 7, 8, 9), 8, ("symbolic", "bare"), (0, 1)),
        "outside_flip": (103, (2, 3, 6, 7), 10, ("bare", "symbolic"), (2, 3)),
        "surface_and_length": (104, (0, 1, 2, 3, 4, 5, 6, 7), 6, ("embedded", "spaced"), (0, 1)),
        "beyond_integer_support": (105, (16, 17, 18, 19, 20, 21), 4, ("bare", "symbolic"), (0, 1)),
    }
    fillers = ("observers reviewed the brass mechanism at dawn.", "the unused catalogue sat beneath blue linen.",
               "a witness inspected the sealed envelope before noon.", "several archivists visited the winter exhibition.",
               "the captain folded the damaged chart quietly.", "another technician unlocked the bottom drawer.",
               "the committee postponed the inspection for several days.", "the assistant returned through the narrow hallway.")
    result = {}
    for name, (seed, depths, repeats, frames, distractors) in config.items():
        rng = random.Random(seed)
        rows = []
        for depth in depths:
            for repeat in range(repeats):
                for false in range(2):
                    frame = frames[repeat % len(frames)]
                    atom = ("True", "False")[false] if repeat % 2 else ("true", "false")[false]
                    inner = render(depth, atom, frame, "as the narrator insists in the margin")
                    sample = rng.choice(fillers)
                    for extra in distractors:
                        noise = " ".join(["not"] * extra + ["True"])
                        outside = f"{sample} Archived unrelated status: {noise}."
                        rows.append(Query(outside, inner, (depth + false) % 2 == 0, f"{name}:{depth}:{repeat}",
                                          depth, extra, false))
        result[name] = rows
    return result


def benchmark():
    path = ASSETS / FILES[0][0]
    items = json.loads(path.read_text(encoding="utf-8"))["examples"]
    rows = {name: [] for name in ("bbh_unary_wrapped", "bbh_unary_native", "bbh_binary_wrapped", "bbh_binary_native")}
    for number, item in enumerate(items):
        words = item["input"].split()
        depth = words.count("not")
        suite = "binary" if {"and", "or"}.intersection(words) else "unary"
        for marked, suffix in ((True, "wrapped"), (False, "native")):
            rows[f"bbh_{suite}_{suffix}"].append(Query("", item["input"], item["target"] == "True",
                                                       str(number), depth, marked=marked))
    return rows


def corpus(train):
    path = ASSETS / (FILES[1][0] if train else "retention/en_ewt-ud-test.conllu")
    lines = [line[9:] for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# text = ")]
    if train:
        return random.Random(860).sample(lines, 192)
    prior_positions = {i * len(lines) // 120 for i in range(120)}
    available = [line for index, line in enumerate(lines) if index not in prior_positions]
    return random.Random(861).sample(available, 120)


if __name__ == "__main__":
    scone_root = f"https://raw.githubusercontent.com/selenashe/ScoNe/{SCONE_REVISION}/scone_nli/test"
    scone_names = ("no_negation", "one_not_scoped", "one_scoped", "one_scoped_one_not_scoped", "two_not_scoped", "two_scoped")
    vision_root = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits"
    collections = {
        "scope": FILES,
        "scope/scone": [(f"scope/scone/{name}.csv", f"{scone_root}/{name}.csv") for name in scone_names],
        "vision": [(f"vision/{name}", f"{vision_root}/{name}") for name in ("optdigits.tra", "optdigits.tes")],
    }
    for folder, entries in collections.items():
        manifest = dict(fetch(entry) for entry in entries)
        (ASSETS / folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
