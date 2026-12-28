"""Score one recipient and one visual distribution on the frozen E9 panel."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path

from inference import torch

from cpu_frozen_followup import write
from cpu_placement import source_programs
from cpu_repair import muted_digit
from cpu_vote_permutation import read_local
from autonomous_vision import pack_pixels
from replication_inventory import digest
from stage_a import QwenHost, value_edit
from stage_b_install import read
from stage_b_plan import match_rows
from validation_data import mnist_source, reduced
from visual_pilot import load_digits


IDENTITY = ("direct", "indirect")


def pack(state, source, pixels, device):
    raw = pack_pixels(pixels, source.vision.pixels, source.vision.mode).double()
    mapped = raw @ state["map"].T
    if state["homogeneous"] is not None:
        mapped += state["homogeneous_scale"] * mapped.norm(dim=-1, keepdim=True) * state["homogeneous"]
    return (mapped * state["scale"]).float().to(device)


def make_prompts(host, frozen, delays, device):
    delay_id = host.tokenizer.encode(" .", add_special_tokens=False)
    if len(delay_id) != 1:
        raise ValueError("Unexpected fixed delay token shape")
    plan = {}
    for category, rows in frozen["prompts"].items():
        for i, row in enumerate(rows):
            prompt_ids = host.tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], add_generation_prompt=True, tokenize=True
            )
            target = host.tokenizer.encode(row["continuation"], add_special_tokens=False)
            if bool(target) == (category in IDENTITY):
                raise ValueError("Prompt continuation schema differs from the registered categories")
            for delay in delays:
                ids = delay_id * delay + prompt_ids + target
                plan[f"{category}/{i}/{delay}"] = (
                    host.input(torch.tensor(ids, device=device))[None],
                    len(ids) - len(target),
                    torch.tensor(target, device=device, dtype=torch.long),
                )
    return plan


def score(host, images, plan, batch, *, text_only=False):
    result = {}
    for key, (question, answer_pos, target) in plan.items():
        answers, losses = [], []
        groups = (None,) if text_only else images.split(batch)
        position = answer_pos - int(text_only)
        for group in groups:
            inputs = question if group is None else torch.cat((group, question.expand(len(group), -1, -1)), dim=1)
            hidden = host.forward(inputs_embeds=inputs)
            if len(target):
                logits = host.head(hidden[:, position:position + len(target)])
                logp_gold = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), target.repeat(len(inputs)), reduction="none"
                )
                losses.extend(logp_gold.reshape(len(inputs), len(target)).mean(1).tolist())
                answers.extend(logits[:, 0].argmax(1).tolist())
            else:
                answers.extend(host.head(hidden[:, position]).argmax(1).tolist())
        repeat = len(images) if text_only else 1
        result[key] = {"answer_ids": answers * repeat, "tail_nll": losses * repeat,
                       "tail_tokens": len(target), "first_reference": int(target[0]) if len(target) else None}
    return result


@contextmanager
def switch_labels(block, slots, axes, labels, scale, shift):
    saved = block.writes[:, slots].clone()
    replacement = axes[:, (labels + shift) % 10] * scale
    try:
        block.writes[:, slots] = replacement.to(saved)
        yield
    finally:
        block.writes[:, slots] = saved


def bank_decision(host, program, raw, source, device):
    pixels = pack(program["port"], source, raw, device)
    for i, weights in program["mlp"].items():
        host.blocks[i].mlp.load_state_dict(weights)
    expected = program["prototype_labels"].to(device)
    slots = program["slots"].to(device)
    classes = torch.nn.functional.one_hot(expected, 10).float()
    return pixels, slots, expected, read_local(host, pixels, host.blocks[4], slots, classes)


@torch.inference_mode()
def run(args):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run Stage B scoring on an allocated Slurm compute node")
    protocol, plan, frozen = read(args.protocol), read(args.plan), read(args.frozen)
    receipt = read(args.checkpoint)
    snapshot = Path(receipt["snapshot"])
    if digest(args.protocol) != plan["protocol_sha256"] or digest(args.frozen) != plan["prompt_manifest_sha256"]:
        raise ValueError("The frozen E9 evaluation design changed")
    if (receipt["revision"], digest(snapshot / "model.safetensors")) != (protocol["revision"], protocol["weights_sha256"]):
        raise ValueError("Source weights changed")
    models, hashes = {}, {}
    for bank in plan["banks"]:
        report = read(args.banks / f"bank_{bank}.json")
        checkpoint = args.banks / f"bank_{bank}.pt"
        if not (report["plan_sha256"] == digest(args.plan) and report["overlay_sha256"] == digest(checkpoint)):
            raise ValueError("A bank differs from its compiled recipe")
        models[bank] = torch.load(checkpoint, weights_only=True, map_location="cpu")
        hashes[bank] = report["overlay_sha256"]
    host = QwenHost(snapshot, protocol, receipt)
    device = torch.device(args.device)
    host.model.to(device)
    source = source_programs()
    expected = plan["evaluation"][args.domain]
    ids = [row["id"] for row in expected]
    if args.domain == "optdigits":
        pixels, labels = load_digits("optdigits.tes")
        match_rows(expected, pixels, labels)
        raw, gold = pixels[ids], labels[ids]
    else:
        pixels, labels = mnist_source()
        raw, gold = reduced(pixels[ids]), labels[ids]
        match_rows([r | {"id": i} for i, r in enumerate(expected)], raw, gold)
    local = {bank: bank_decision(host, state, raw, source, device)[3][1].tolist() for bank, state in models.items()}
    state = models[args.bank]
    raster, slots, prototypes, (local_vocabulary, teacher) = bank_decision(host, state, raw, source, device)
    attention = host.base.layers[-1].self_attn
    digits = torch.tensor(state["vocab"]["digit"], device=device)
    aliases = set(digits.tolist())
    for digit in range(10):
        alternatives = host.tokenizer.encode(f" {digit}", add_special_tokens=False)
        if len(alternatives) == 1:
            aliases.add(alternatives[0])
    contexts = make_prompts(host, frozen, plan["delays"], device)
    placement = score(host, raster, contexts, args.batch)
    placement_text = score(host, raster, contexts, args.batch, text_only=True)
    comparisons = {}
    for donor, program in models.items():
        span = slice(*program["value_span"])
        with value_edit(attention, span, program["value_delta"]):
            record = {"scores": score(host, raster, contexts, args.batch),
                      "source_teacher": local[donor], "recipient_teacher": teacher.tolist()}
            if donor == args.bank:
                record["text_only"] = score(host, raster, contexts, args.batch, text_only=True)
                with muted_digit(host.blocks[4], slots):
                    record["mute"] = score(host, raster, contexts, args.batch)
                mapping = torch.nn.functional.one_hot(prototypes, 10).float()
                scale = program["port"]["scale"] * state["lexical_gain"] / 16
                record["switches"] = {}
                for shift in (1, 2):
                    with switch_labels(host.blocks[4], slots, state["lexical_axis"].to(device),
                                       prototypes, scale, shift):
                        classes = torch.roll(mapping, shift, dims=1)
                        top, voted = read_local(host, raster, host.blocks[4], slots, classes)
                        moved = score(host, raster, contexts, args.batch)
                    required = (teacher + shift) % 10
                    verified = (voted == required) & (top == digits[required]) & (local_vocabulary == digits[teacher])
                    record["switches"][str(shift)] = {
                        "verified": verified.tolist(), "target": digits[required].tolist(), "scores": moved,
                    }
            comparisons[donor] = record
        print("E9", args.bank, args.domain, donor, "complete", flush=True)
    host.model.cpu()
    host.verify_head()
    write(args.output, {"recipient": args.bank, "arm": "D2", "domain": args.domain,
                        "ids": ids, "labels": gold.tolist(), "digit_ids": digits.tolist(),
                        "digit_aliases": sorted(aliases), "transport": comparisons, "placement": placement,
                        "placement_text_only": placement_text,
                        "manifest_sha256": digest(args.plan), "overlays": hashes,
                        "local_vocabulary": local_vocabulary.tolist(),
                        "local_prototype_accuracy": float((teacher.cpu() == gold).double().mean())})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank")
    cli.add_argument("domain", choices=("optdigits", "mnist"))
    for name in ("protocol", "checkpoint", "plan", "frozen", "banks", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--batch", type=int, default=12)
    run(cli.parse_args())
