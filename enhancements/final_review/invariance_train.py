"""Fixed-budget QV control and counterfactual following/invariance ablations."""

import argparse
from pathlib import Path
import time

from cpu_frozen_contexts import encode
from cpu_frozen_followup import require_cpu, write
from decision_probe import class_writes, enable_cuda, inference_device
from e3_accessibility import installation, load_design, retention_panels, rows
from e5_supplement import rewrite
from e7_selective import development, embed, gradient_rows, logits, training_loss
from inference import torch
from replication_inventory import digest


def counterfactual_loss(model, edits, train, rng, invariant):
    device = inference_device(model)
    subset = torch.randperm(len(train["rasters"]), generator=rng)[:8].to(device)
    rasters = train["rasters"][subset]
    shift = (3, 4)[int(torch.randint(2, (1,), generator=rng))]
    _, _, _, pad, prompt, _ = train["identity"][int(torch.randint(len(train["identity"]), (1,), generator=rng))]
    embedded = embed(model, rasters, pad + prompt, device)
    expected = model.digits[(train["teacher"][subset] + shift) % 10]
    mapping = (model.bank_labels + shift) % 10
    with class_writes(model, mapping, False), gradient_rows(model, edits):
        loss = torch.nn.functional.cross_entropy(logits(model, embedded, -1), expected)
        loss.backward()
    if not invariant:
        return float(loss.detach()), None
    _, _, _, pad, prompt, tail = train["unrelated"][int(torch.randint(len(train["unrelated"]), (1,), generator=rng))]
    embedded = embed(model, rasters, pad + prompt + tail, device)
    positions = slice(len(pad) + 1, embedded.shape[1] - 1)
    with torch.no_grad(), gradient_rows(model, edits):
        ref = logits(model, embedded, positions).flatten(0, -2).log_softmax(dim=-1)
    with class_writes(model, mapping, False), gradient_rows(model, edits):
        changed = logits(model, embedded, positions).flatten(0, -2).log_softmax(dim=-1)
        locality = torch.nn.functional.kl_div(changed, ref, log_target=True, reduction="batchmean")
        locality.backward()
    return float(loss.detach()), float(locality.detach())


@torch.no_grad()
def development_cuda(model, edits, raster, label, view, baseline=None):
    hits, losses, tokens = [], [], []
    device = inference_device(model)
    with rewrite(model, edits):
        for kind, _, _, pad, prompt, tail in view:
            first = len(pad) + len(prompt)
            predictions, loss_sum = [], 0.0
            for group in raster.split(24):
                inputs = embed(model, group, pad + prompt + tail, device)
                values = logits(model, inputs, slice(first, first + max(1, len(tail))))
                if kind == "identity":
                    predictions.append(values[:, 0].argmax(-1).cpu())
                else:
                    target = torch.tensor(tail, device=device).repeat(len(group))
                    loss_sum += float(torch.nn.functional.cross_entropy(values.flatten(0, 1), target, reduction="sum"))
            if kind == "identity":
                hits.append((torch.cat(predictions) == torch.from_numpy(label)).double().mean().item())
            else:
                losses.append(loss_sum / (len(raster) * len(tail)))
                tokens.append(len(tail))
    nll = sum(x * n for x, n in zip(losses, tokens)) / sum(tokens)
    return {"retrieval": sum(hits) / len(hits), "unrelated_nll": nll,
            "excess_nll": None if baseline is None else nll - baseline}


def run(args):
    require_cpu()
    if args.replay_anchor and (args.arm, args.seed, args.bank) != ("qv", 62721, "60101"):
        raise ValueError("The archived anchor replay is fixed to QV, seed 62721, bank 60101.")
    protocol, manifest = load_design()
    started = time.perf_counter()
    with torch.no_grad():
        if args.vista_gate:
            from vista_recompile import audited_installation

            model, _, replay = audited_installation(args.bank, args.panel, args.vista_gate)
        else:
            model, _, replay = installation(args.bank, args.panel)
        ids = model.panel["cohorts"]["digit_roles"]
        fit = ids["construction"]
        held = ids["selection"]
        rasters = model.image(model.pixels[fit], model.source.vision.mode)
        selection = model.image(model.pixels[held], model.source.vision.mode)
        _, teachers = model.local(model.bank_labels, rasters)
        delays = protocol["E3"]["delays"]
        contexts = list(rows(model.host, manifest["probes"]["E3_fit"], delays))
        dev_contexts = list(rows(model.host, manifest["probes"]["E3_evaluation"], delays))
        apparel = model.image(model.panel["garment_guards"], model.source.basis[:, 8])
        operands = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
        arithmetic = model.pack(model.source.dot.pack(operands))
        train = {
            "rasters": rasters, "labels": model.digits[model.labels[fit]], "teacher": teachers,
            "identity": [r for r in contexts if r[0] == "identity"],
            "unrelated": [r for r in contexts if r[0] != "identity"],
            "text": [encode(model.host, s) for s in model.panel["calibration"][:32]],
            "guards": [rasters, apparel, arithmetic],
        }
        labels_dev = model.digits[model.labels[held]].numpy()
        parity = None
        if args.cuda:
            _, _, _, pad, prompt, tail = dev_contexts[0]
            parity = enable_cuda(model, {"v": model.delta.T}, selection, pad, prompt, tail)
            for name in ("rasters", "labels", "teacher"):
                train[name] = train[name].cuda()
            train["guards"] = [group.cuda() for group in train["guards"]]
            selection = selection.cuda()
            model.digits = model.digits.cuda()
            model.bank_labels = model.bank_labels.cuda()
        dev = (selection, labels_dev, dev_contexts)
        develop = development_cuda if args.cuda else development
        placement = develop(model, {}, *dev)
    device = inference_device(model)
    edits = {"q": torch.nn.Parameter(torch.zeros_like(model.delta.T, dtype=torch.float32, device=device)),
             "v": torch.nn.Parameter(model.delta.T.float().detach().to(device).clone())}
    optimizer = torch.optim.AdamW(edits.values(), lr=0.0003, betas=(0.9, 0.999), weight_decay=0)
    original_rng = torch.Generator().manual_seed(args.seed)
    causal_rng = torch.Generator().manual_seed(args.seed + 13000)
    losses = []
    steps = 240 if args.replay_anchor else 120
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, edits, train, step, original_rng, {"batch_images": 8, "weights": (4, 2, 2)}, device)
        extra = counterfactual_loss(model, edits, train, causal_rng, args.arm == "follow_invariance") if args.arm != "qv" else (None, None)
        torch.nn.utils.clip_grad_norm_(edits.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append({"step": step, "e7": loss, "following_ce": extra[0], "invariance_kl": extra[1]})
        if step % 15 == 0:
            print(args.arm, args.seed, step, round(time.perf_counter() - started, 1), flush=True)
    delta = {key: parameter.detach().cpu().clone() for key, parameter in edits.items()}
    score = develop(model, delta, *dev, placement["unrelated_nll"])
    if args.cuda:
        model.host.model.cpu()
        model.digits = model.digits.cpu()
        model.bank_labels = model.bank_labels.cpu()
    if args.replay_anchor:
        if abs(score["retrieval"] - 0.5327777778) > 0.005 or abs(score["excess_nll"] - 0.097049) > 0.02:
            raise ValueError(f"QV anchor replay departed from its archived development behavior: {score}")
    with torch.no_grad(), rewrite(model, delta):
        retention = retention_panels(model)
        local = model.skills()
    model.host.verify_head()
    metadata = {"bank": args.bank, "checkpoint_sha256": model.host.identity["sha256"],
                "span": [model.span.start, model.span.stop], "arm": args.arm, "seed": args.seed,
                "training_steps": steps, "reconstructed_archived_anchor": args.replay_anchor,
                "portability_gate_sha256": replay.get("portability_gate_sha256"),
                "training_device": device.type, "cuda_parity": parity}
    checkpoint_path = args.output.with_suffix(".pt")
    with checkpoint_path.open("xb") as stream:
        torch.save(metadata | {"edits": delta}, stream)
    write(args.output, metadata | {"runtime_sec": time.perf_counter() - started, "replay": replay, "losses": losses,
                                  "trained_overlay_sha256": digest(checkpoint_path), "development": score,
                                  "retention": retention, "local_skills": local})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("qv", "follow", "follow_invariance"))
    parser.add_argument("seed", type=int, choices=(62721, 62722, 62723))
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank", default="60101")
    parser.add_argument("--replay-anchor", action="store_true")
    parser.add_argument("--vista-gate", type=Path)
    parser.add_argument("--cuda", action="store_true")
    run(parser.parse_args())
