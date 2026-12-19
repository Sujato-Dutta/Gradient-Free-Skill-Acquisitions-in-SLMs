"""Evaluate archived joint weights on a second, document-clustered language corpus."""

import argparse
import hashlib
import random
from pathlib import Path

from inference import CPU_IDS, torch

from multimodal_data import retention_data
from multimodal_hosts import MODELS, OUT, ROOT, StudyHost, read
from multimodal_verify import apply_overlay
from pilot import write
from replication_core import sentence_batches, text_nll
from replication_inventory import digest


SOURCE = ROOT / "en_gum-r2.17-test.conllu"
PROTOCOL = OUT / "gum_protocol.json"


def cohort():
    _, held, _ = retention_data()
    excluded = set(held)
    documents = {}
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if line.startswith("# newdoc id = "):
            doc = line.removeprefix("# newdoc id = ")
            documents[doc] = []
        elif line.startswith("# text = "):
            value = line.removeprefix("# text = ")
            if 35 <= len(value) < 230 and value not in excluded:
                documents[doc].append(value)
                excluded.add(value)
    rng = random.Random(16331)
    return {doc: rng.sample(rows, min(10, len(rows))) for doc, rows in documents.items() if rows}


def protocol(docs):
    return {"source": "UD_English-GUM r2.17 test split", "source_sha256": digest(SOURCE), "cpu_ids": CPU_IDS,
            "code_sha256": digest(Path(__file__)), "models": list(MODELS),
            "document_ids": list(docs), "sentence_count": sum(map(len, docs.values())),
            "data_sha256": hashlib.sha256("\n".join(sum(docs.values(), [])).encode()).hexdigest(),
            "criterion": "same +5% PPL retention margin, independent document bootstrap; no model selection or weight refit"}


def document_ratio(before, after, counts, docs):
    sizes = list(map(len, docs.values()))
    diffs = torch.stack([chunk.sum() for chunk in (after - before).split(sizes)])
    tokens = torch.stack([chunk.sum() for chunk in counts.split(sizes)])
    sample = torch.randint(len(docs), (5000, len(docs)), generator=torch.Generator().manual_seed(16333))
    ratios = (diffs[sample].sum(1) / tokens[sample].sum(1)).exp()
    return {"ppl_ratio": float((diffs.sum() / tokens.sum()).exp()),
            "ci95": torch.quantile(ratios, torch.tensor([0.025, 0.975], dtype=ratios.dtype)).tolist(),
            "tokens": int(tokens.sum()), "documents": len(docs), "sentences": len(counts)}


@torch.inference_mode()
def score(name, docs):
    path = OUT / name / "gum_retention.json"
    if path.exists():
        return
    host = StudyHost(name)
    run = read(OUT / name / "results.json")["arms"]["joint"]
    overlay = Path(run["overlay"]["path"])
    if digest(overlay) != run["overlay"]["sha256"]:
        raise ValueError(f"Frozen joint checkpoint changed on {name}")
    inputs = sentence_batches(host, sum(docs.values(), []))
    before, counts = text_nll(host, inputs)
    apply_overlay(host, overlay)
    after, checked_counts = text_nll(host, inputs)
    torch.testing.assert_close(counts, checked_counts)
    report = document_ratio(before, after, counts, docs) | {"protocol_sha256": digest(PROTOCOL),
                                                           "overlay_sha256": run["overlay"]["sha256"]}
    host.verify_head()
    write(path, report)
    print(name, "GUM PPL", report["ppl_ratio"], report["ci95"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    args = parser.parse_args()
    docs = cohort()
    config = protocol(docs)
    if args.stage == "plan":
        if PROTOCOL.exists():
            raise FileExistsError(PROTOCOL)
        write(PROTOCOL, config)
        print("Fixed GUM cohort", config["sentence_count"], "sentences", len(docs), "documents", flush=True)
    else:
        if read(PROTOCOL) != config or torch.get_num_threads() != 2:
            raise ValueError("Supplemental protocol drift")
        for name in MODELS:
            score(name, docs)
