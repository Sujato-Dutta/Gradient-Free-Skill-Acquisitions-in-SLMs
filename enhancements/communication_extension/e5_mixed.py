"""Score locked mixed contexts and freeze the placement-competent subset first."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import time

from arr_followup import execution
from cpu_f5_routing import learn, query_edit, suppress_value
from cpu_frozen_contexts import context_score, digit_aliases, encode
from cpu_frozen_followup import require_cpu, write
from e3_accessibility import HERE, LOCKED, PRIOR, PROTOCOL, installation, load_design, retention_panels
from inference import torch
from multimodal_hosts import read
from replication_inventory import digest
from replication_study import task_metrics
from validation_data import mnist_source, reduced


IDENTITY = ("direct", "indirect")


def context_rows(host, design, delays):
    period = encode(host, " .")
    if len(period) != 1:
        raise ValueError("Expected single-token period in the locked host")
    for category, items in design.items():
        for index, item in enumerate(items):
            prompt = encode(host, item["prompt"])
            continuation = encode(host, item["continuation"])
            for delay in delays:
                yield f"{category}/{index}/{delay}", category, period * delay, prompt, continuation


def evaluate(c, delta, packed, arms, p, design, alias):
    score = {}
    for key, category, pad, prompt, tail in context_rows(c.host, design, p["delays"]):
        answer = len(pad) + len(prompt)

        def oracle(query):
            keep = torch.zeros_like(query[..., 0], dtype=torch.bool)
            if packed is not None and category in IDENTITY:
                keep[:, answer] = True
            return keep

        patch = suppress_value(c, delta, oracle) if arms == "oracle" else nullcontext()
        with patch:
            rec = context_score(c.host, packed, pad, prompt, tail, alias)
        score[key] = {name: rec[name] for name in ("answer_ids", "tail_tokens", "tail_nll", "premature_rate",
                                                    "premature_any", "stem_nll")}
        score[key]["first_continuation_id"] = tail[0] if tail else None
    return score


def baseline_competence(context, image_rows):
    selected = {}
    for key, row in context.items():
        first = row["first_continuation_id"]
        if first is not None:
            selected[key] = [i for i, observed in zip(image_rows, row["answer_ids"], strict=True) if observed == first]
    return selected


def rank_one(panel, c, bank):
    """Reconstruct only the previously tested rank-one F5 edit."""
    spec = read(PRIOR / "f5_routing_protocol.json")
    if bank != spec["bank"]:
        source, _, checks = installation(spec["bank"], panel)
    else:
        source, checks = c, {}
    fit = source.panel["cohorts"]["digit_roles"][spec["fit_image_role"]]
    ids = [i for label in range(10) for i in [j for j in fit if int(source.labels[j]) == label][:spec["fit_images_per_digit"]]]
    pixels = source.image(source.pixels[ids], source.source.vision.mode)
    result = learn(source, pixels, source.panel["calibration"], spec)
    prior = read(PRIOR / "runs/3714771/60101.json")
    for name, calculated in (("lda_separation", result["separation"]), ("key_contrast", result["key_contrast"])):
        if not abs(calculated - prior[name]) <= 3e-4 * max(1, abs(prior[name])):
            raise ValueError(f"Frozen rank-one replay differed in {name}")
    return result["edit"], {"source_bank": spec["bank"], "selection": "Frozen F5 edit", "failed_f5_gate": True} | checks


def load_pixels(c, design, domain):
    import hashlib

    def sha(tensor):
        return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()

    if domain == "optdigits":
        rows = design["E5_optdigits"]
        ix = [r["id"] for r in rows]
        pixels, labels = c.pixels[ix], c.labels[ix]
    else:
        rows = design["MNIST"]["E5"]
        ix = [r["id"] for r in rows]
        images, labels = mnist_source()
        pixels, labels = reduced(images[ix]), labels[ix]
        if any(sha(x) != r["packed_source_sha256"] for x, r in zip(pixels, rows, strict=True)):
            raise ValueError("Reduced MNIST source differs from freeze")
    for pixel, label, row in zip(pixels, labels, rows, strict=True):
        if int(label) != row["label"] or sha((pixel * 16).round().to(torch.uint8)) != row["raster_sha256"]:
            raise ValueError("Mixed-context raster manifest differs from freeze")
    return c.image(pixels, c.source.vision.mode), ix, labels


@torch.inference_mode()
def run(bank, panel, domain, arm, output):
    require_cpu()
    start = time.perf_counter()
    protocol, design = load_design()
    p = protocol["E5"]
    c, d2, checks = installation(bank, panel)
    raster, ids, labels = load_pixels(c, design, domain)
    context_inputs = {"marker_only": c.image(torch.zeros_like(c.pixels[:1]), c.source.vision.mode), "no_image": None}
    alias = digit_aliases(c.host)
    path_base = output.parent / f"e5_{bank}_{domain}_placement.json"
    hashes = {"protocol": digest(PROTOCOL), "locked_inputs": digest(LOCKED), "panel": digest(panel)}
    if arm != "placement":
        baseline = read(path_base)
        if baseline["hashes"] != hashes or baseline["image_ids"] != ids or baseline["bank"] != bank:
            raise ValueError("Placement baseline has different frozen inputs")
        hashes["placement_record"] = digest(path_base)
    delta = d2 if arm == "original_value" else c.delta
    q_patch = nullcontext()
    if arm == "rank_one":
        correction, record = rank_one(panel, c, bank)
        q_patch = query_edit(c, correction)
        checks["permanent_control"] = record
    print(bank, domain, arm, "begin", flush=True)
    with (nullcontext() if arm == "placement" else c.value_edit(delta)), q_patch:
        scored = evaluate(c, delta, raster, arm, p, design["prompts"], alias)
        controls = {k: evaluate(c, delta, v, arm, p, design["prompts"], alias) for k, v in context_inputs.items()}
        # This oracle suppresses the entire added value term on every pure-text
        # position. It has no autonomous pure-text or local-skill checkpoint.
        if arm != "oracle":
            retention = retention_panels(c)
            skills = c.skills()
            skills["digit_fresh_local"] = task_metrics(c.host, raster, labels, c.digits.tolist())
        else:
            retention, skills = baseline["retention"], None
    c.host.verify_head()
    result = {"bank": bank, "domain": domain, "arm": arm, "execution": execution(), "hashes": hashes,
              "source_replay": checks, "checkpoint": c.host.identity, "elapsed_seconds": time.perf_counter() - start,
              "image_ids": ids, "labels": labels.tolist(), "digits": c.digits.tolist(), "digit_aliases": alias.tolist(),
              "raster": scored, "controls": controls, "retention": retention, "skills": skills}
    if arm == "placement":
        result["placement_competent_rows"] = baseline_competence(scored, ids)
    write(output, result)
    print(bank, domain, arm, "finished", result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", choices=("60101", "60103", "60107", "60109", "60113"))
    cli.add_argument("panel", type=Path)
    cli.add_argument("domain", choices=("optdigits", "mnist"))
    cli.add_argument("arm", choices=("placement", "original_value", "counterfactual_value", "oracle", "rank_one"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.bank, args.panel, args.domain, args.arm, args.output)
