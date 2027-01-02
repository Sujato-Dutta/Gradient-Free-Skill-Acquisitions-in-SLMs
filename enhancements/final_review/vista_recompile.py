"""Audit Vista's reconstruction before admitting a separately labeled CF pilot."""

import argparse
import copy
import os
from pathlib import Path
import time

from autonomous_vision import pack_pixels
from cpu_class_transport import answer_scores
from cpu_confirm_transport import Confirmation
from cpu_frozen_followup import require_cpu, write
from cpu_placement import source_programs, text_panels
from cpu_transport import components
from e3_accessibility import PRIOR, load_design, retention_panels
from inference import torch
from multimodal_hosts import StudyHost, read
from replication_core import Port, sentence_batches, text_nll
from replication_inventory import digest
from visual_pilot import load_digits


@torch.no_grad()
def initialize(bank, panel_path):
    prior = read(PRIOR / "frozen_followup_protocol.json")
    panel = torch.load(panel_path, weights_only=True, map_location="cpu")
    hold = read(PRIOR / "confirmation_cohorts.json")
    story = read(PRIOR / "confirmation_story_panel.json")
    setup = read(PRIOR / "confirmation_followup_protocol.json")
    selected = prior["f3"] | {"gain": prior["gain"]}
    model = Confirmation(setup, bank, panel, hold, story, selected)
    route_b = PRIOR / "runs" / str(prior["route_b_job"]) / f"{bank}.json"
    archive = read(route_b)
    if archive["slot_ids"] != model.slot_ids:
        raise ValueError("The Vista compilation changed the archived slot indices.")
    prompt = model.prompts[0]
    d2 = model.reference()
    with model.value_edit(d2):
        d2_top, _ = answer_scores(model.host, model.raster, prompt, model.digits)
    model.d2_fixture = d2_top[:, :12].clone()
    expected = torch.tensor(archive["token_ids"]["image"][:len(prompt["delays"])])
    truth = model.digits[model.truth]
    historical_d2 = float((expected == truth).double().mean())
    vista_d2 = float((d2_top == truth).double().mean())
    agreement = float((d2_top == expected).double().mean())
    receipt = {"source_record_sha256": digest(route_b), "original_token_replay": agreement,
               "vista_recompile": True}
    print("Historical and Vista D2 development readout", historical_d2, vista_d2, agreement, flush=True)
    return model, d2, receipt, historical_d2, vista_d2


@torch.no_grad()
def capture_reconstruction(model, d2, bank, key):
    attrs = ("slots", "slot_ids", "bank_labels", "per_class", "digits", "raster",
             "truth", "prompts", "ids", "vocab", "d2_fixture", "story_before", "story_counts")
    port = model.pack.__self__
    return {
        "bank": bank, "key": key, "host_sha256": model.host.identity["sha256"], "d2": d2, "cf": model.delta,
        "attrs": {name: getattr(model, name) for name in attrs},
        "port": {name: getattr(port, name) for name in ("map", "scale", "homogeneous", "homogeneous_scale")},
        "mlp": {layer: model.host.blocks[layer].mlp.state_dict() for layer in (3, 4)},
        "span": [model.span.start, model.span.stop],
    }


@torch.no_grad()
def restore_reconstruction(bundle, panel_path, key, *, retention):
    if bundle["key"] != key or bundle["bank"] != "60101":
        raise ValueError("The Vista compiled snapshot uses different frozen inputs.")
    model = Confirmation.__new__(Confirmation)
    model.host = host = StudyHost("tinystories")
    if bundle["host_sha256"] != host.identity["sha256"]:
        raise ValueError("The compiled snapshot has different host weights.")
    model.panel = torch.load(panel_path, weights_only=True, map_location="cpu")
    model.source = source_programs()
    model.pixels, model.labels = load_digits("optdigits.tra")
    model.delta = bundle["cf"]
    for name, value in bundle["attrs"].items():
        setattr(model, name, value)
    port = Port.__new__(Port)
    for name, value in bundle["port"].items():
        setattr(port, name, value)
    model.pack = port.pack
    model.image = lambda raster, marker: model.pack(pack_pixels(raster, model.source.vision.pixels, marker))
    for layer, state in bundle["mlp"].items():
        host.blocks[layer].mlp.load_state_dict(state, strict=True)
    model.block = host.blocks[4]
    _, attention, _, groups = components(host)
    if groups != 1 or bundle["span"] != [15 * attention.head_dim, 16 * attention.head_dim]:
        raise ValueError("Unexpected head span in the compiled snapshot.")
    model.span = slice(*bundle["span"])
    model.v_proj = attention.v_proj
    model.native = model.v_proj.weight[model.span].clone()
    with model.value_edit(bundle["d2"]):
        check, _ = answer_scores(host, model.raster[:12], model.prompts[0], model.digits)
    if not torch.equal(check, model.d2_fixture):
        raise ValueError("The cached Vista reconstruction failed its answer-token fixture.")
    if retention:
        model.story_tokens = sentence_batches(host, read(PRIOR / "confirmation_story_panel.json")["texts"])
        # Score native text before applying the two installed MLPs for the reference.
        for layer in bundle["mlp"]:
            host.blocks[layer].mlp.load_state_dict(host.initial[layer], strict=True)
        model.text = text_panels(host, model.panel)
        for layer, state in bundle["mlp"].items():
            host.blocks[layer].mlp.load_state_dict(state, strict=True)
    host.verify_head()
    return model


def audited_installation(bank, panel_path, gate_path, *, retention=True):
    import fcntl

    gate = read(gate_path)
    if bank != gate["bank"] or not gate["eligible"] or not gate["replay"].get("vista_recompile"):
        raise ValueError("The Vista recompile did not pass its independently registered pilot gate.")
    key = {"gate": digest(gate_path), "panel": digest(panel_path)}
    cache = gate_path.with_suffix(".compiled.pt")
    with cache.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists():
            model, d2, receipt, old, new = initialize(bank, panel_path)
            if (receipt, old, new) != (gate["replay"], gate["archived_d2_accuracy"], gate["recompiled_d2_accuracy"]):
                raise ValueError("The fresh Vista compile disagrees with the recorded portability gate.")
            temporary = cache.with_suffix(f".{os.getpid()}.tmp")
            try:
                with temporary.open("xb") as stream:
                    torch.save(capture_reconstruction(model, d2, bank, key), stream)
                temporary.replace(cache)
            finally:
                temporary.unlink(missing_ok=True)
    bundle = torch.load(cache, weights_only=True, map_location="cpu")
    if "model" not in locals():
        model = restore_reconstruction(bundle, panel_path, key, retention=retention)
    return model, bundle["d2"], gate["replay"] | {"portability_gate_sha256": key["gate"]}


@torch.inference_mode()
def run(args):
    require_cpu()
    _, manifest = load_design()
    start = time.perf_counter()
    model, d2, receipt, historical_d2, vista_d2 = initialize(args.bank, args.panel)
    prompt = model.prompts[0]
    truth = model.digits[model.truth]
    with model.value_edit(model.delta):
        cf_top, _ = answer_scores(model.host, model.raster, prompt, model.digits)
        local = model.skills()
        text = retention_panels(model)
    cf_acc = float((cf_top == truth).double().mean())
    worst = max(v["ci95"][1] for v in text.values())
    expected_skills = {"digit": 489 / 580, "apparel": 195 / 256, "dot": 233 / 240}
    if args.bank != "60101":
        raise ValueError("No registered skill references for this feasibility gate")
    change = {k: local[k]["greedy"]["correct"] / local[k]["greedy"]["n"] - ref
              for k, ref in expected_skills.items()}
    eligible = cf_acc >= 0.50 and worst <= 1.05 and min(change.values()) >= -0.05
    model.host.verify_head()
    write(args.output, {
        "bank": args.bank, "replay": receipt, "frozen_prompt": prompt,
        "archived_d2_accuracy": historical_d2, "recompiled_d2_accuracy": vista_d2,
        "recompiled_cf_accuracy": cf_acc, "retention": text, "local_greedy_changes": change,
        "eligible": eligible, "seconds": time.perf_counter() - start,
    })
    print("Vista feasibility", eligible, "CF", cf_acc, "PPL upper", worst, "local changes", change, flush=True)
    if eligible and args.run_cf_p1:
        from decision_probe import run as score

        for domain in ("optdigits", "mnist"):
            spec = copy.copy(args)
            spec.domain = domain
            spec.output = args.output.with_name(f"{args.output.stem}_{domain}.json")
            spec.checkpoint = spec.prompt_manifest = None
            spec.families, spec.delays, spec.batch, spec.mechanisms = 1, [0], 12, True
            score(spec, installed=(model, d2, receipt), frozen=(None, manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", choices=("60101",))
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-cf-p1", action="store_true")
    run(parser.parse_args())
