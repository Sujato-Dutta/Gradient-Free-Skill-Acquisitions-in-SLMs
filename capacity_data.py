"""Disjoint, larger cohorts for retention noninferiority and stress tests."""

import json
import random
from pathlib import Path

from fetch_assets import ASSETS, fetch
from interference_data import text_splits
from scope_data import Query


def fresh_text():
    path = ASSETS / "retention/en_ewt-ud-test.conllu"
    rows = [line[9:] for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# text = ")]
    prior = {i * len(rows) // 120 for i in range(120)}
    old = random.Random(861).sample([i for i in range(len(rows)) if i not in prior], 120)
    prior.update(old)
    prior.update(text_splits()["test_indices"])
    indices = random.Random(713662).sample([i for i in range(len(rows)) if i not in prior], 600)
    return [rows[i] for i in indices], indices


def fresh_vision_indices(total):
    old = json.loads(Path("results/vision/pilot.json").read_text(encoding="utf-8"))
    latest = json.loads(Path("results/interference/vision.json").read_text(encoding="utf-8"))
    excluded = set(old["official_test_indices"]) | set(latest["fresh_vision_indices"])
    return [i for i in range(total) if i not in excluded]


def fresh_scope():
    descriptions = (
        "A coastal station recorded the reading before dawn", "The jury received a second sealed envelope",
        "A visitor left the lantern beside a stone wall", "The watchmaker returned the borrowed instrument",
        "An editor consulted the handwritten index", "The courier waited under the railway clock",
        "The laboratory moved the specimen to another room", "Three sailors reviewed the relevant instructions",
        "The curator examined a faded photograph", "A weather report reached the village that afternoon",
        "A clerk rewrote the title on a clean sheet", "The last tenant signaled across the courtyard",
        "The expedition recorded a message at the stone bridge", "An archivist checked the alternative transcription",
        "The technician compared two printed copies", "The monument stood beyond the western gate",
    )
    records = []
    for frame, description in enumerate(descriptions):
        for depth in range(8):
            for false in (0, 1):
                for decoy in (1, 2):
                    word = ("True", "False")[false]
                    call = "not " if frame % 2 == 0 else "It is not the case that "
                    outside = f"{description}. The unrelated formula was {'not ' * decoy}True."
                    records.append(Query(outside, call * depth + word, (depth + false) % 2 == 0,
                                         f"confirm:{frame}:{depth}", depth, decoy, false))
    return records


if __name__ == "__main__":
    root = "https://ossci-datasets.s3.amazonaws.com/mnist"
    expected = {"t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
                "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"}
    for name, checksum in expected.items():
        _, actual = fetch((f"vision/mnist/{name}", f"{root}/{name}"))
        if actual["sha256"] != checksum:
            raise ValueError(f"MNIST SHA-256 mismatch for {name}")
