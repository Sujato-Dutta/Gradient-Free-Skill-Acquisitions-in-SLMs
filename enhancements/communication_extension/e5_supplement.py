"""Absolute competence and same-input continuation KL on the locked E5 suite."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time

import numpy as np

from arr_followup import execution
from cpu_frozen_contexts import digit_aliases
from cpu_frozen_followup import require_cpu, write
from cpu_transport import components
from e3_accessibility import LOCKED, installation, load_design, retention_panels
from e5_mixed import IDENTITY, context_rows, load_pixels, rank_one
from inference import torch
from multimodal_hosts import StudyHost, read
from replication_inventory import digest


@contextmanager
def rewrite(c, deltas):
    """Apply only existing Q/K/V rows and restore them after evaluation."""
    _, attention, _, _ = components(c.host)
    originals = {}
    try:
        for key, delta in deltas.items():
            if key not in {"q", "k", "v"}:
                raise ValueError(f"Unsupported attention tensor: {key}")
            rows = getattr(attention, f"{key}_proj").weight[c.span]
            originals[key] = (rows, rows.clone())
            rows.add_(delta.to(rows))
        yield
    finally:
        for rows, before in originals.values():
            rows.copy_(before)


def trial(c, checkpoint, payload, pad, prompt, tail, expected, digits, aliases):
    host = c.host
    ids = torch.tensor(pad + prompt + tail)
    first = int(payload is not None) + len(pad) + len(prompt) - 1
    length = max(1, len(tail))
    inputs = host.input(ids).unsqueeze(0)
    groups = (None,) if payload is None else payload.split(16)
    result = {k: [] for k in ("answer", "digit_emission", "first_gold_correct", "all_gold_correct",
                              "first_gold_prob", "nll", "kl")}
    for offset, images in enumerate(groups):
        n = 1 if images is None else len(images)
        emb = inputs if images is None else torch.cat((images, inputs.expand(n, -1, -1)), dim=1)
        reference = host.forward(inputs_embeds=emb)[:, first:first + length]
        active = reference
        if checkpoint:
            with rewrite(c, checkpoint):
                active = host.forward(inputs_embeds=emb)[:, first:first + length]
        if tail:
            target = ids[-len(tail):].expand(n, -1)
        elif expected is not None:
            target = digits[expected[offset * 16:offset * 16 + n]].reshape(-1, 1)
        else:
            target = None
        flat = active.reshape(-1, host.width)
        ref_flat = reference.reshape(-1, host.width)
        tops, logs, kl = [], [], []
        for start in range(0, len(flat), 128):
            stop = start + 128
            p = torch.log_softmax(host.head(flat[start:stop]), -1)
            tops.append(p.argmax(-1))
            if target is not None:
                token = target.reshape(-1)[start:stop]
                logs.append(p.gather(1, token[:, None]).squeeze(1))
            if tail:
                q = torch.log_softmax(host.head(ref_flat[start:stop]), -1) if checkpoint else p
                kl.append((q.exp() * (q - p)).sum(-1))
        top = torch.cat(tops).reshape(n, length)
        result["answer"].extend(top[:, 0].tolist())
        result["digit_emission"].extend(torch.isin(top[:, 0], aliases).tolist())
        if target is not None:
            correct = top == target
            log = torch.cat(logs).reshape(n, length)
            result["first_gold_correct"].extend(correct[:, 0].tolist())
            result["all_gold_correct"].extend(correct.all(1).tolist())
            result["first_gold_prob"].extend(log[:, 0].exp().tolist())
            result["nll"].extend((-log.mean(1)).tolist())
        if tail:
            result["kl"].extend(torch.cat(kl).reshape(n, length).mean(1).tolist())
    return result | {"scored_tokens": length}


def locked_subsets(rows, image_ids):
    competent = {}
    stories = []
    for key, value in rows.items():
        category = key.split("/")[0]
        if category in IDENTITY:
            continue
        competent[key] = [i for i, ok in zip(image_ids, value["first_gold_correct"], strict=True) if ok]
        if category == "story":
            stories.extend((key, i, p) for i, p in zip(image_ids, value["first_gold_prob"], strict=True))
    stories.sort(key=lambda x: (-x[2], tuple(map(int, x[0].split("/")[1:])), x[1]))
    top = {key: [] for key in rows if key.startswith("story/")}
    for key, image, _ in stories[:int(np.ceil(len(stories) / 4))]:
        top[key].append(image)
    return {"competent": competent, "story_top_quartile": top}


@torch.inference_mode()
def run(args):
    require_cpu()
    protocol, design = load_design()
    recipient, original, replay = installation(args.bank, args.panel)
    rasters, ids, gold = load_pixels(recipient, design, args.domain)
    aliases = digit_aliases(recipient.host)
    if args.arm == "selective":
        selected = torch.load(args.selective, map_location="cpu", weights_only=True)
        if selected["bank"] != args.bank or selected["span"] != [recipient.span.start, recipient.span.stop]:
            raise ValueError("Selective checkpoint is for a different bank or row span")
        if selected["checkpoint_sha256"] != recipient.host.identity["sha256"]:
            raise ValueError("Selective checkpoint has a different pretrained source")
        delta = selected["edits"]
    elif args.arm == "rank_one":
        q, replay["rank_one"] = rank_one(args.panel, recipient, args.bank)
        delta = {"v": recipient.delta.T, "q": q}
    else:
        delta = {"D2": {"v": original.T}, "CF": {"v": recipient.delta.T}}.get(args.arm, {})
    gain = getattr(args, "gain", 1.0)
    if gain != 1:
        delta = {name: change * gain for name, change in delta.items()}
    output = {"bank": args.bank, "domain": args.domain, "arm": args.arm, "image_ids": ids,
              "checkpoint": recipient.host.identity, "manifest_sha256": digest(LOCKED), "execution": execution(),
              "replay": replay, "labels": gold.tolist(), "results": {}}
    if args.arm in ("D2", "CF"):
        output["relative_value_gain"] = gain
    if args.arm == "selective":
        output["selective_checkpoint_sha256"] = digest(args.selective)
    marker = recipient.image(torch.zeros_like(recipient.pixels[:1]), recipient.source.vision.mode)
    if args.arm == "stock":
        recipient.host = StudyHost(recipient.host.name)
        arms = {"none": None}
    else:
        arms = {"raster": rasters, "marker": marker, "none": None}
    if args.arm not in ("stock", "placement"):
        baseline = read(args.output.parent / f"e5extra_{args.bank}_{args.domain}_placement.json")
        if baseline["image_ids"] != ids or baseline["manifest_sha256"] != output["manifest_sha256"]:
            raise ValueError("Freeze the matched placement subsets before scoring any active edit")
        output["placement_subsets_sha256"] = digest(args.output.parent / f"e5extra_{args.bank}_{args.domain}_placement.json")
    started = time.perf_counter()
    for arm, payload in arms.items():
        rows = {}
        for key, category, pad, prompt, tail in context_rows(recipient.host, design["prompts"], protocol["E5"]["delays"]):
            rows[key] = trial(recipient, delta, payload, pad, prompt, tail, gold if arm == "raster" else None, recipient.digits, aliases)
        output["results"][arm] = rows
        print(args.bank, args.domain, args.arm, arm, "complete", flush=True)
    if args.arm == "placement":
        output["frozen_subsets"] = locked_subsets(output["results"]["raster"], ids)
    if args.arm != "stock":
        with (rewrite(recipient, delta) if delta else nullcontext()):
            output["retention"] = retention_panels(recipient)
            output["local_skills"] = recipient.skills()
    recipient.host.verify_head()
    output["elapsed_sec"] = time.perf_counter() - started
    write(args.output, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank")
    cli.add_argument("domain", choices=("optdigits", "mnist"))
    cli.add_argument("arm", choices=("stock", "placement", "D2", "CF", "rank_one", "selective"))
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--selective", type=Path)
    cli.add_argument("--gain", type=float, default=1.0, help="Scale the frozen analytical edit at the reference gain")
    args = cli.parse_args()
    if args.arm == "selective" and args.selective is None:
        cli.error("--selective is required for a fitted checkpoint")
    if args.gain != 1 and (args.arm not in ("D2", "CF") or not np.isfinite(args.gain) or args.gain < 0):
        cli.error("--gain requires a finite nonnegative scale on D2 or CF")
    run(args)
