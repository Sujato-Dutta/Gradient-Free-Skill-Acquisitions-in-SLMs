"""Measure CPU replay costs and score the historical token-delay control."""

import argparse
import json
import os
from time import perf_counter
from pathlib import Path

from arr_followup import execution, overlay
from inference import torch
from multimodal_hosts import StudyHost, read

from replay import AUDIT, BATCH, OUT, images, losses, metrics, predict, words


def delays(host, pixels, labels, digits, report):
    punctuation = words(host, " .", "cpu")
    if punctuation.shape[1] != 1:
        raise ValueError("The fixed neutral continuation must be one token on both hosts")
    prompts = read(Path("enhancements/protocol.json"))["heldout"]["question_forms"][0]
    grouped = []
    for i, prompt in enumerate(prompts):
        rows = torch.arange(i, len(pixels), len(prompts))
        grouped.append((rows, words(host, prompt + " Answer:", "cpu")))
    longest = None
    for size in (0, 1, 2, 4, 8):
        for name in ("neutral_only", "question_after_delay"):
            scores = torch.empty((len(labels), host.model.config.vocab_size))
            for rows, query in grouped:
                parts = (pixels[rows], punctuation.expand(len(rows), size, -1))
                if name == "question_after_delay":
                    parts += (query.expand(len(rows), -1, -1),)
                entries = torch.cat(parts, dim=1)
                scores[rows] = predict(host, entries, "cpu")
                if name == "question_after_delay" and size == 8:
                    if longest is None or entries.shape[1] > longest.shape[1]:
                        longest = entries
            report[name][str(size)] = metrics(scores, digits, labels)
    return longest


def preflight_sentences():
    fixture = Path(__file__).with_name("replay_text.json")
    if fixture.is_file():
        return read(fixture)["ewt_sentences"]
    from multimodal_data import retention_data

    return retention_data()[1][::10]


@torch.inference_mode()
def run(name, output, require_slurm):
    if require_slurm and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Remote CPU profiling must run under Slurm")
    if torch.get_num_threads() != 2:
        raise RuntimeError("The CPU profile uses two intra-op threads")
    started = perf_counter()
    host = StudyHost(name)
    overlay(host, f"{name}/joint")
    host.verify_head()
    load_seconds = perf_counter() - started
    layout = read(OUT / name / "layout.json")
    pixels, labels = images("donor_intervention", read(AUDIT), layout)
    digits = torch.tensor(layout["vocab"]["digit"])
    report = {"neutral_only": {}, "question_after_delay": {}}
    started = perf_counter()
    entries = delays(host, pixels, labels, digits, report)
    delay_seconds = perf_counter() - started
    selected = entries[torch.arange(768) % len(entries)]
    began = perf_counter()
    emitted = [host.head(host.forward(inputs_embeds=batch)[:, -1]).argmax(dim=-1).tolist()
               for batch in selected.split(BATCH)]
    vision_seconds = perf_counter() - began
    sentences = preflight_sentences() * 4
    began = perf_counter()
    text_nll, token_counts = losses(host, sentences, "cpu")
    text_seconds = perf_counter() - began
    report.update({"host": name, "execution": execution(), "load_and_verify_seconds": load_seconds,
                   "historical_delay_seconds": delay_seconds,
                   "vision": {"sequences": len(selected), "positions_per_sequence": int(selected.shape[1]),
                              "seconds": vision_seconds, "sequences_per_second": len(selected) / vision_seconds,
                              "prediction_ids": [token for batch in emitted for token in batch]},
                   "text": {"sentences": len(sentences), "scored_tokens": sum(token_counts),
                            "seconds": text_seconds, "scored_tokens_per_second": sum(token_counts) / text_seconds,
                            "nll_total": float(text_nll.sum())}})
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(f"{name}: {report['vision']['sequences_per_second']:.1f} sequences/s, "
          f"{report['text']['scored_tokens_per_second']:.1f} scored text tokens/s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("babyllama", "tinystories"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--require-slurm", action="store_true")
    args = parser.parse_args()
    run(args.host, args.output, args.require_slurm)
