"""Broader language retention tests on the frozen models and joint overlays."""

import argparse
import json
import random
import re
import sys
from pathlib import Path

from inference import CPU_IDS, torch
from multimodal_freeze import MANIFEST, freeze
from multimodal_hosts import MODELS, StudyHost, read
from multimodal_retention import document_ratio
from multimodal_robustness import ROOT
from multimodal_verify import apply_overlay
from pilot import write
from replication_core import sentence_batches, text_nll
from replication_inventory import digest
from replication_study import boot_accuracy, pair_text


ASSETS = Path("assets/replication/robustness")
WIKI = ASSETS / "wikitext_test.parquet"
LAMBADA = ASSETS / "lambada_test.jsonl"
PROTOCOL = ROOT / "language_protocol.json"
WINDOWS = (32, 96)


def wikipedia():
    sys.path.append(str(Path("assets/replication/olmo_deps").resolve()))
    import pyarrow.parquet as pq

    articles = {}
    name = None
    contents = pq.ParquetFile(WIKI).read(columns=["text"])
    for item in contents["text"].to_pylist():
        row = item.strip()
        if re.fullmatch(r"= [^=].*[^=] =", row) and not row.startswith("= ="):
            name = row.strip("= ")
            articles.setdefault(name, [])
        elif name and len(row.split()) >= 16 and not row.startswith("="):
            words = row.split()
            for start in range(0, len(words) - 15, 32):
                articles[name].append(" ".join(words[start:start + 32]))
    rng = random.Random(441221)
    return {title: rng.sample(rows, min(6, len(rows))) for title, rows in articles.items() if rows}


def narrative():
    rows = [json.loads(line)["text"].strip() for line in LAMBADA.read_text(encoding="utf-8").splitlines() if line]
    candidates = [i for i, row in enumerate(rows) if 42 <= len(row.split()) <= 125]
    indices = random.Random(441223).sample(candidates, 160)
    return [(i, rows[i]) for i in indices]


def schedule(wiki, stories):
    return {"cpu_ids": CPU_IDS, "code_sha256": digest(Path(__file__)), "freeze_sha256": digest(MANIFEST),
            "wikitext_source_revision": read(ASSETS / "wikitext_source.json")["sha"],
            "wikitext_sha256": digest(WIKI), "wikitext_text_units": sum(map(len, wiki.values())), "article_ids": list(wiki),
            "lambada_sha256": digest(LAMBADA), "lambada_ids": [i for i, _ in stories], "context_lengths": list(WINDOWS),
            "models": list(MODELS), "gptbert_overlay": "centered_joint", "other_overlays": "joint",
            "metrics": "paired article bootstrap on WikiText perplexity; final-word NLL and full-token greedy match on LAMBADA"}


def narrative_inputs(host, stories, context):
    output = []
    for index, row in stories:
        _, word = row.rsplit(maxsplit=1)
        start = len(row) - len(word)
        tokenized = host.tokenizer(row, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        ids = tokenized.input_ids
        target = next((j for j, (_, end) in enumerate(tokenized.offset_mapping) if end > start), None)
        if target is None or target < 2:
            raise ValueError(f"Cannot locate the final word in LAMBADA passage {index}")
        beginning = max(0, target - context)
        output.append((ids[beginning:], target - beginning))
    return output


def narrative_nll(host, instances):
    correctness, counts, losses, predictions = [], [], [], []
    for start in range(0, len(instances), 12):
        batch = instances[start:start + 12]
        padded = host.padded([ids for ids, _ in batch])
        hidden = host.forward(input_ids=padded)
        lengths = [len(ids) - last for ids, last in batch]
        rows = [k for k, length in enumerate(lengths) for _ in range(length)]
        positions = [pos for ids, last in batch for pos in range(last - 1, len(ids) - 1)]
        logits = host.head(hidden[rows, positions])
        targets = padded[rows, torch.tensor(positions) + 1]
        cost = torch.nn.functional.cross_entropy(logits, targets, reduction="none").double()
        top = logits.argmax(dim=1)
        losses.extend(float(group.sum()) for group in cost.split(lengths))
        correctness.extend(bool(group.all()) for group in (top == targets).split(lengths))
        predictions.extend(group.tolist() for group in top.split(lengths))
        counts.extend(lengths)
    return torch.tensor(losses, dtype=torch.float64), torch.tensor(counts), correctness, predictions


@torch.inference_mode()
def run(name, manifest, wiki, stories):
    path = ROOT / name / "language.json"
    if path.exists():
        return
    host = StudyHost(name)
    selected = f"{name}/centered_joint" if name == "gptbert" else f"{name}/joint"
    checkpoint = manifest["files"][selected]
    wiki_batches = sentence_batches(host, sum(wiki.values(), []))
    story_inputs = {n: narrative_inputs(host, stories, n) for n in WINDOWS}
    native_wiki, tokens = text_nll(host, wiki_batches)
    native_story = {n: narrative_nll(host, inputs) for n, inputs in story_inputs.items()}
    apply_overlay(host, Path(checkpoint["path"]))
    current_wiki, counts = text_nll(host, wiki_batches)
    torch.testing.assert_close(counts, tokens)
    report = {"wikitext": document_ratio(native_wiki, current_wiki, counts, wiki), "lambada": {},
              "frozen_overlay": checkpoint, "protocol_sha256": digest(PROTOCOL)}
    for n, inputs in story_inputs.items():
        nll, count, correct, words = narrative_nll(host, inputs)
        baseline, old_count, old_correct, old_words = native_story[n]
        torch.testing.assert_close(count, old_count)
        report["lambada"][str(n)] = {"last_word_ppl": pair_text(nll, baseline, count), "examples": len(correct),
                                    "native_exact": sum(old_correct), "edited_exact": sum(correct),
                                    "paired_exact": boot_accuracy(correct, old_correct),
                                    "word_token_agreement": sum(a == b for a, b in zip(words, old_words, strict=True)),
                                    "native_per_item": old_correct, "edited_per_item": correct}
    host.verify_head()
    write(path, report)
    print(name, "WikiText PPL", report["wikitext"]["ppl_ratio"],
          "LAMBADA", {n: r["edited_exact"] for n, r in report["lambada"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    manifest = freeze()
    if torch.get_num_threads() != 2:
        raise ValueError("Run on two logical CPU cores")
    wiki, stories = wikipedia(), narrative()
    config = schedule(wiki, stories)
    if args.stage == "plan":
        if PROTOCOL.exists():
            raise FileExistsError(PROTOCOL)
        write(PROTOCOL, config)
        PROTOCOL.chmod(0o444)
        print(f"Frozen independent language protocol over {len(wiki)} articles and {len(stories)} stories", flush=True)
        return
    if read(PROTOCOL) != config:
        raise ValueError("Locked language protocol changed")
    for name in ([args.model] if args.model else MODELS):
        run(name, manifest, wiki, stories)


if __name__ == "__main__":
    main()
