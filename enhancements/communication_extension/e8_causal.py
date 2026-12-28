"""Hold image and text fixed while intervening on the installed digit classifier."""

import argparse
from pathlib import Path
import time

import numpy as np

from arr_followup import execution
from cpu_frozen_contexts import digit_aliases
from cpu_frozen_followup import FrozenRecipient, load_bank, require_cpu, write
from cpu_repair import muted_digit
from e3_accessibility import LOCKED, installation, load_design
from e5_mixed import IDENTITY, context_rows, load_pixels
from e5_supplement import rewrite
from e6_gain import context
from inference import torch
from replication_inventory import digest


def score(c, raster, plan):
    return {key: context(c, raster, pads, stem, tail) for key, _, pads, stem, tail in plan}


def tidy(records):
    return {k: {"answer_ids": r["answer_ids"].tolist(),
                "tail_nll": r["tail_nll"].tolist() if r["tail_nll"] is not None else [],
                "tail_tokens": r["tail_tokens"]} for k, r in records.items()}


def preference(records, target, source, digits, aliases):
    top = np.stack([row["answer_ids"] for row in records.values()])
    discordant = target != source
    follows_target = (top == digits[target]).mean(0)
    follows_source = (top == digits[source]).mean(0)
    return {"discordant": discordant.tolist(), "recipient": follows_target.tolist(), "donor": follows_source.tolist(),
            "recipient_minus_donor": (follows_target - follows_source).tolist(),
            "emission": np.isin(top, aliases).mean(0).tolist()}


def switches(c, raster, plan, normal, teacher, original_local, aliases):
    result = {}
    sham = np.stack([row["answer_ids"] for row in normal.values()])
    for s in (1, 2):
        with c.permuted(s) as mapping:
            active_local, active_teacher = c.local(mapping, raster)
            swapped = score(c, raster, plan)
        required = (teacher + s) % len(c.digits)
        expected = c.digits[required]
        verified = (active_teacher == required) & (active_local == expected) & (original_local == c.digits[teacher])
        selected = np.stack([row["answer_ids"] for row in swapped.values()])
        result[str(s)] = {"verified": verified.tolist(), "target": expected.tolist(), "scores": tidy(swapped),
                          "correct": (selected == expected.numpy()).mean(0).tolist(),
                          "sham": (sham == expected.numpy()).mean(0).tolist(),
                          "emits": np.isin(selected, aliases).mean(0).tolist()}
    return result


@torch.inference_mode()
def run(args):
    require_cpu()
    started = time.perf_counter()
    protocol, manifest = load_design()
    rr, d2, receipt = installation(args.recipient, args.panel)
    pixels, ids, labels = load_pixels(rr, manifest, args.domain)
    aliases = digit_aliases(rr.host).numpy()
    digits = rr.digits.numpy()
    plan = [row for row in context_rows(rr.host, manifest["prompts"], protocol["E5"]["delays"])
            if args.include_identity or row[1] not in IDENTITY]
    selected = {}
    selective_hashes = {}
    if args.selective_folder is not None:
        for donor in protocol["E3"]["banks"]:
            path = args.selective_folder / f"{donor}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["bank"] != donor or checkpoint["checkpoint_sha256"] != rr.host.identity["sha256"]:
                raise ValueError("Selective donor manifest does not match E8")
            if checkpoint["span"] != [rr.span.start, rr.span.stop]:
                raise ValueError("Selective donor uses a different attention span")
            selected[donor] = checkpoint["edits"]
            selective_hashes[donor] = digest(path)
    result = {"recipient": args.recipient, "arm": args.arm, "manifest_sha256": digest(LOCKED), "receipt": receipt,
              "domain": args.domain, "execution": execution(), "ids": ids, "labels": labels.tolist(),
              "digit_ids": digits.tolist(), "digit_aliases": aliases.tolist(), "transport": {}}
    if args.arm == "selective":
        result["selective_checkpoint_sha256"] = selective_hashes
    _, target = rr.local(rr.bank_labels, pixels)
    for donor in protocol["E3"]["banks"]:
        bank = load_bank(args.bundles, donor)
        if bank["image_ids"] != rr.ids:
            raise ValueError("Donor and recipient historical raster order differ")
        torch.testing.assert_close(bank["raster"], rr.raster, rtol=1e-6, atol=1e-6)
        src = FrozenRecipient(bank, retention=False)
        _, source_teacher = src.local(src.bank_labels, pixels)
        if args.arm == "selective":
            delta = selected[donor]
        else:
            value = {"D2": d2, "CF": rr.delta}[args.arm] if donor == args.recipient else bank["deltas"][args.arm]
            delta = {"v": value.T}
        with rewrite(rr, delta):
            top = score(rr, pixels, plan)
            report = {"preference": preference(top, target.numpy(), source_teacher.numpy(), digits, aliases),
                      "source_teacher": source_teacher.tolist(), "recipient_teacher": target.tolist(), "scores": tidy(top)}
            if donor == args.recipient:
                local, teacher = rr.local(rr.bank_labels, pixels)
                with muted_digit(rr.block, rr.slots):
                    muted = score(rr, pixels, plan)
                report["mute"] = tidy(muted)
                report["switches"] = switches(rr, pixels, plan, top, teacher, local, aliases)
            result["transport"][donor] = report
        src.host.verify_head()
        del src
        print(args.recipient, args.domain, args.arm, donor, "complete", flush=True)
    rr.host.verify_head()
    result["elapsed_sec"] = time.perf_counter() - started
    write(args.output, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recipient")
    cli.add_argument("domain", choices=("optdigits", "mnist"))
    cli.add_argument("arm", choices=("D2", "CF", "selective"))
    cli.add_argument("panel", type=Path)
    cli.add_argument("bundles", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--selective-folder", type=Path)
    cli.add_argument("--include-identity", action="store_true")
    args = cli.parse_args()
    if args.arm == "selective" and args.selective_folder is None:
        cli.error("--selective-folder is required for selective edits")
    run(args)
