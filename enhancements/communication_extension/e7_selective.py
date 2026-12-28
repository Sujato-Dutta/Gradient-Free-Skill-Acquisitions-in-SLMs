"""Train objectives on registered construction contexts and save deployable rows."""

import argparse
from contextlib import contextmanager
from itertools import product
from pathlib import Path
import time

import numpy as np

from arr_followup import execution
from cpu_frozen_contexts import encode
from cpu_frozen_followup import require_cpu, write
from cpu_gradient_transport import PROTOCOL as OLD_OPTIMIZER, fit as fit_old
from cpu_repair import gram
from cpu_transport import components
from e3_accessibility import HERE, installation, load_design, retention_panels, rows
from e5_supplement import rewrite
from e6_gain import context
from inference import torch
from multimodal_hosts import read
from replication_inventory import digest


DESIGN = HERE / "e7_design.json"
FUNCTIONAL = torch.nn.functional


@contextmanager
def gradient_rows(c, edits):
    """Differentiate the forward expression for selected existing linear rows."""
    _, attention, _, _ = components(c.host)

    def hook(delta):
        def update(_module, args, output):
            updated = output[..., c.span] + FUNCTIONAL.linear(args[0], delta)
            return torch.cat((output[..., :c.span.start], updated, output[..., c.span.stop:]), dim=-1)
        return update

    handles = [getattr(attention, f"{name}_proj").register_forward_hook(hook(delta)) for name, delta in edits.items()]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def logits(c, embeddings, positions):
    return c.host.head(c.host.forward(inputs_embeds=embeddings)[:, positions])


def keep_distribution(c, edits, embeddings, positions):
    with torch.no_grad():
        base = torch.log_softmax(logits(c, embeddings, positions), -1)
    with gradient_rows(c, edits):
        active = torch.log_softmax(logits(c, embeddings, positions), -1)
    return FUNCTIONAL.kl_div(active.flatten(0, -2), base.flatten(0, -2), reduction="batchmean", log_target=True)


def embed(c, pixel, ids, device):
    token = c.host.input(torch.as_tensor(ids, device=device)).unsqueeze(0)
    return torch.cat((pixel, token.expand(len(pixel), -1, -1)), dim=1)


def training_loss(c, corrections, training, step, random, settings, device):
    n = settings["batch_images"]
    rasters, labels = training["rasters"], training["labels"]
    sample = torch.randperm(len(rasters), generator=random)[:n].to(device)
    pictures = rasters[sample]
    relevant = training["identity"]
    unrelated = training["unrelated"]
    i, j = [int(torch.randint(len(array), (1,), generator=random).item()) for array in (relevant, unrelated)]
    _, _, _, pads, qu, _ = relevant[i]
    visual = embed(c, pictures, pads + qu, device)
    with gradient_rows(c, corrections):
        digit_loss = FUNCTIONAL.cross_entropy(logits(c, visual, -1), labels[sample])
    digit_loss.backward()
    _, _, _, pads, bad, tail = unrelated[j]
    anti = embed(c, pictures, pads + bad + tail, device)
    # Last continuation token is a target only. Include the question tokens and all
    # continuation predictions in the locality objective.
    locality = keep_distribution(c, corrections, anti, slice(len(pads) + 1, anti.shape[1] - 1))
    (locality * settings["weights"][0]).backward()
    tokens = training["text"][step % len(training["text"])]
    ids = c.host.input(torch.tensor(tokens, device=device))[None]
    text = keep_distribution(c, corrections, ids, slice(0, len(tokens) - 1))
    (text * settings["weights"][1]).backward()
    group = training["guards"][step % len(training["guards"])]
    idx = torch.randperm(len(group), generator=random)[:n].to(device)
    guard = keep_distribution(c, corrections, group[idx], -1)
    (guard * settings["weights"][2]).backward()
    return [float(x.detach()) for x in (digit_loss, locality, text, guard)]


@torch.no_grad()
def development(c, edits, raster, label, view, baseline=None):
    predictions, losses, tokens = [], [], []
    with rewrite(c, edits):
        for kind, _, _, pad, stem, tail in view:
            case = context(c, raster, pad, stem, tail)
            if kind == "identity":
                predictions.append(case["answer_ids"] == label)
            else:
                losses.append(case["tail_nll"])
                tokens.append(len(tail))
    retrieval = float(np.mean(predictions))
    nll = float(np.average(np.array(losses).mean(1), weights=tokens))
    return {"retrieval": retrieval, "unrelated_nll": nll,
            "excess_nll": None if baseline is None else nll - baseline}


def rank(trial):
    acc, excess = trial["retrieval"], trial["excess_nll"]
    return (0, excess, -acc, trial["steps"]) if acc >= .5 else (1, -acc, excess, trial["steps"])


def selective(c, method, seed, train, dev, spec, device, candidates, metadata):
    """Keep every prespecified evaluation and the exact selected weight delta."""
    history = []
    best = None
    for config, (rate, kl_weights) in enumerate(product(spec["rate"], spec["kl_weight_sets"])):
        edits = {key: torch.nn.Parameter(c.delta.T.float().detach().clone().to(device) if key == "v"
                                         else torch.zeros_like(c.delta.T, dtype=torch.float32, device=device))
                 for key in method}
        opt = torch.optim.AdamW(edits.values(), lr=rate, betas=(.9, .999), weight_decay=0)
        rng = torch.Generator().manual_seed(seed)
        start = time.perf_counter()
        samples = []
        for step in range(1, spec["steps"] + 1):
            opt.zero_grad(set_to_none=True)
            loss = training_loss(c, edits, train, step, rng, spec | {"weights": kl_weights}, device)
            if not np.isfinite(loss).all():
                raise ArithmeticError(f"Nonfinite training loss at step {step}: {loss}")
            torch.nn.utils.clip_grad_norm_(edits.values(), spec["grad_clip"], error_if_nonfinite=True)
            opt.step()
            samples.append(loss)
            if step % 30 == 0:
                print("training", config, step, "elapsed_s", round(time.perf_counter() - start, 2), flush=True)
            if step in spec["save_at"]:
                record = {"configuration": config, "lr": rate, "kl_weights": kl_weights, "steps": step,
                          "mean_latest_training_loss": np.mean(samples[-30:], axis=0).tolist(),
                          "optimizer_wall_seconds": time.perf_counter() - start}
                record.update(development(c, edits, *dev))
                state = {key: d.detach().cpu().clone() for key, d in edits.items()}
                candidate = candidates / f"config_{config}_step_{step}.pt"
                with candidate.open("xb") as stream:
                    torch.save(metadata | {"edits": state, "development": record}, stream)
                history.append(record)
                if best is None or rank(record) < rank(best[0]):
                    best = record, state
                print("development", record, flush=True)
    return best[1], best[0], history


def original_objective(c, seed):
    p = read(OLD_OPTIMIZER)
    x, targets, protect = c.objective("counterfactual", 0)
    weight, ridge_ratio = (c.protocol[k] for k in ("protection_weight", "relative_ridge"))
    combined = gram(x) + weight * protect
    ridge = ridge_ratio * combined.diag().mean().clamp_min(1e-12)
    penalty = weight * protect + ridge * torch.eye(len(combined), dtype=combined.dtype)
    y = targets / 32
    p["scale"] = float(y.square().mean().sqrt() / x.square().sum(dim=1).mean().sqrt().clamp_min(1e-12))
    learned, chosen, trace = fit_old(x, y, penalty, torch.zeros_like(c.delta), seed, p)
    return {"v": learned.T.float()}, chosen, trace


def run(args):
    require_cpu()
    if digest(DESIGN) != DESIGN.with_suffix(".sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("Frozen E7 configuration changed")
    protocol, manifest = load_design()
    spec = read(DESIGN)
    if args.seed not in spec["seeds"] or args.bank not in protocol["E3"]["banks"]:
        raise ValueError("Unknown seed or bank")
    device = torch.device("cpu")
    start = time.perf_counter()
    print(args.bank, args.method, args.seed, "initializing", flush=True)
    with torch.no_grad():
        c, _, source = installation(args.bank, args.panel)
        c.host.verify_head()
        ids = c.panel["cohorts"]["digit_roles"]
        train_ids, eval_ids = ids["construction"], ids["selection"]
        if set(train_ids) & set(eval_ids):
            raise ValueError("E7 development and training rasters overlap")
        train_raster, dev_raster = (c.image(c.pixels[idx], c.source.vision.mode) for idx in (train_ids, eval_ids))
        delays = protocol["E3"]["delays"]
        train_rows = list(rows(c.host, manifest["probes"]["E3_fit"], delays))
        dev_rows = list(rows(c.host, manifest["probes"]["E3_evaluation"], delays))
        operands = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
        apparel = c.image(c.panel["garment_guards"], c.source.basis[:, 8])
        arithmetic = c.pack(c.source.dot.pack(operands))
        train = {"rasters": train_raster, "labels": c.digits[c.labels[train_ids]],
                 "identity": [row for row in train_rows if row[0] == "identity"],
                 "unrelated": [row for row in train_rows if row[0] != "identity"],
                 "text": [encode(c.host, sentence) for sentence in c.panel["calibration"][:32]],
                 "guards": [train_raster, apparel, arithmetic]}
        label = c.digits[c.labels[eval_ids]].numpy()
        comparison = development(c, {}, dev_raster, label, dev_rows)
        dev = (dev_raster, label, dev_rows, comparison["unrelated_nll"])
    metadata = {"bank": args.bank, "method": args.method, "seed": args.seed,
                "checkpoint_sha256": c.host.identity["sha256"], "span": [c.span.start, c.span.stop],
                "design_sha256": digest(DESIGN)}
    if args.method == "analytical_V":
        edits = {"v": c.delta.T.float()}
        chosen, trace = development(c, edits, *dev), []
    elif args.method == "adamw_existing_V":
        edits, chosen, trace = original_objective(c, args.seed)
        chosen |= development(c, edits, *dev)
    else:
        candidates = args.output.with_suffix("").with_name(args.output.stem + "_candidates")
        candidates.mkdir()
        edits, chosen, trace = selective(c, spec["methods"][args.method], args.seed, train, dev, spec["selective"],
                                         device, candidates, metadata)
    with torch.no_grad(), rewrite(c, edits):
        retention = retention_panels(c)
        local = c.skills()
        c.host.verify_head()
    payload = metadata | {"edits": edits}
    with args.output.with_suffix(".pt").open("xb") as stream:
        torch.save(payload, stream)
    write(args.output, {k: v for k, v in payload.items() if k != "edits"} |
          {"source": source, "execution": execution(), "eligible_parameter_count": sum(x.numel() for x in edits.values()),
           "parameter_count": c.host.identity["parameters"], "elapsed": time.perf_counter() - start,
           "development_placement": comparison, "chosen": chosen, "trials": trace, "construction_ids": train_ids,
           "development_ids": eval_ids, "retention": retention, "local_skills": local})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank")
    cli.add_argument("method", choices=("analytical_V", "adamw_existing_V", "selective_V", "selective_QV", "selective_QKV"))
    cli.add_argument("seed", type=int)
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    run(cli.parse_args())
