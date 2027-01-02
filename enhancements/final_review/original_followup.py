"""Run original-lineage causal probes and direct matched-gain comparisons."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

import decision_probe
from cpu_frozen_contexts import digit_aliases
from cpu_frozen_followup import require_cpu, write
from e3_accessibility import LOCKED, rows, load_design
from e5_mixed import context_rows, load_pixels
from e5_supplement import rewrite
from e6_gain import PROTOCOL as GAIN_PROTOCOL, context
from e7_selective import development
from inference import torch
from multimodal_hosts import read
from original_replay import restore_original
from replication_inventory import digest
from summarize_probe import IDENTITY, IRRELEVANT, aggregate, average, stat


def checked_qv(model, bank, checkpoint, receipt_path):
    checksum = digest(checkpoint)
    receipt = read(receipt_path)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if checksum != receipt["sha256"] or payload["seed"] != receipt["seed"]:
        raise ValueError("The QV checkpoint differs from its recorded receipt")
    if (payload["bank"], payload["method"], payload["checkpoint_sha256"], payload["span"]) != (
        bank, "selective_QV", model.host.identity["sha256"], [model.span.start, model.span.stop],
    ) or set(payload["edits"]) != {"q", "v"}:
        raise ValueError("The checkpoint is not a frozen QV overlay for this installation")
    return payload["edits"], checksum, payload["seed"]


def match(model, qv):
    protocol, manifest = load_design()
    roles = model.panel["cohorts"]["digit_roles"]
    ids = roles["selection"]
    if set(ids) & set(roles["construction"]) or set(ids) & {r["id"] for r in manifest["E5_optdigits"]}:
        raise ValueError("Development-gain selection overlaps fitting or held-out images")
    raster = model.image(model.pixels[ids], model.source.vision.mode)
    labels = model.digits[model.labels[ids]].numpy()
    view = list(rows(model.host, manifest["probes"]["E3_evaluation"], protocol["E3"]["delays"]))
    qv_result = development(model, qv, raster, labels, view)
    gain_spec = read(GAIN_PROTOCOL)["E6"]
    trials = []
    for name in gain_spec["gain_labels"]:
        scale = float(Fraction(name) / Fraction(gain_spec["anchor"]))
        trial = development(model, {"v": model.delta.T * scale}, raster, labels, view)
        trials.append({"gain": name, "scale": scale, **trial})
    chosen = min(trials, key=lambda trial: (
        abs(trial["retrieval"] - qv_result["retrieval"]), trial["unrelated_nll"], trial["scale"],
    ))
    return {"qv": qv_result, "gain_grid": trials, "chosen": chosen, "development_ids": ids}


def heldout(model, qv, scale, domain):
    protocol, manifest = load_design()
    raster, ids, labels = load_pixels(model, manifest, domain)
    plan = list(context_rows(model.host, manifest["prompts"], protocol["E5"]["delays"]))
    digits = model.digits[labels].numpy()
    aliases = digit_aliases(model.host).numpy()
    reports = {}
    vectors = {}
    for name, edits in (("CF", {"v": model.delta.T * scale}), ("QV", qv)):
        with rewrite(model, edits):
            traces = {key: context(model, raster, pads, stem, tail) for key, _, pads, stem, tail in plan}
            retention = model.corpus_retention()
        recoded = {}
        for key, record in traces.items():
            top = record["answer_ids"]
            nll = record["tail_nll"]
            recoded[key] = {"arm": {"retrieval": (top == digits).tolist(),
                                   "digit_emission": np.isin(top, aliases).tolist(),
                                   "nll": nll.tolist() if nll is not None else None}}
            record["answer_ids"] = top.tolist()
            record["tail_nll"] = nll.tolist() if nll is not None else None
        bins = aggregate(recoded, labels.numpy(), {})
        means = {k: average([bins[c]["arm"][k] for c in cats]) for k, cats in (
            ("retrieval", IDENTITY), ("digit_emission", ("factual",)), ("nll", ("factual",)),
        )}
        vectors[name] = means
        reports[name] = {"predictions": traces, "retention": retention,
                         "metrics": {key: stat(value) for key, value in means.items()}}
    changes = {key: stat(vectors["QV"][key] - value) for key, value in vectors["CF"].items()}
    model.host.verify_head()
    return {"image_ids": ids, "labels": labels.tolist(), "reports": reports,
            "QV_minus_CF": changes, "within_3pp_observed_retrieval": abs(changes["retrieval"]["estimate"]) <= 0.03}


@torch.inference_mode()
def main(args):
    require_cpu()
    model, d2, replay = restore_original(
        args.bank, args.bundles, args.panel, retention=args.stage == "score", sidecar=args.sidecar,
    )
    if not replay["eligible"]:
        raise ValueError(f"The archived installation did not replay: {replay}")
    if args.checkpoint is not None:
        qv, checksum, seed = checked_qv(model, args.bank, args.checkpoint, args.checkpoint_receipt)
    if args.stage == "probe":
        args.prompt_manifest = None
        args.targeted = True
        args.mechanisms = True
        decision_probe.run(args, installed=(model, d2, replay), frozen=load_design())
        return
    provenance = {"bank": args.bank, "qv_sha256": checksum, "seed": seed,
                  "replay": replay, "panel_sha256": digest(args.panel), "e5_manifest_sha256": digest(LOCKED)}
    if args.stage == "select":
        write(args.output, provenance | match(model, qv))
        return
    chosen = read(args.selection)
    if any(chosen[key] != value for key, value in provenance.items()):
        raise ValueError("The frozen development selection uses a different model or panel")
    result = heldout(model, qv, chosen["chosen"]["scale"], args.domain)
    write(args.output, provenance | result | {
        "domain": args.domain, "gain": chosen["chosen"], "selector_sha256": digest(args.selection),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("probe", "select", "score"))
    cli.add_argument("bank")
    cli.add_argument("bundles", type=Path)
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--checkpoint-receipt", type=Path)
    cli.add_argument("--sidecar", type=Path)
    cli.add_argument("--selection", type=Path)
    cli.add_argument("--domain", choices=("optdigits", "mnist"))
    cli.add_argument("--families", type=int, choices=(1, 2, 4), default=4)
    cli.add_argument("--delays", type=int, nargs="+", choices=(0, 2, 8), default=[0, 8])
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--cuda", action="store_true")
    args = cli.parse_args()
    if args.stage in ("score", "select") and args.checkpoint is None:
        cli.error("Gain selection and scoring require an archived QV checkpoint")
    if args.checkpoint is not None and args.checkpoint_receipt is None:
        cli.error("A checkpoint requires its archived checksum and seed receipt")
    if args.stage != "select" and args.domain is None:
        cli.error("Probe and scoring stages require a dataset")
    if args.stage == "score" and args.selection is None:
        cli.error("Held-out score requires a saved development selection")
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    main(args)
