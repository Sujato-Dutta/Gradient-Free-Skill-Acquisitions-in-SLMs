"""Optimize the exact analytical value objective with matched AdamW controls."""

import argparse
import json
import os
from pathlib import Path
import time

from cpu_class_transport import HERE, Transport
from cpu_repair import gram, solve
from inference import torch
from multimodal_hosts import read
from replication_inventory import digest


PROTOCOL = Path(__file__).with_name("gradient_transport_protocol.json")


def fit(x, y, penalty, initial, seed, p):
    outcomes = []
    best = None
    for multiplier in p["learning_rate_rms_multipliers"]:
        generator = torch.Generator().manual_seed(seed)
        delta = initial.detach().clone().requires_grad_(True)
        lr = multiplier * p["scale"]
        optimizer = torch.optim.AdamW([delta], lr=lr, betas=p["betas"], weight_decay=0)
        start = time.perf_counter()
        for step in range(1, p["steps"] + 1):
            ids = torch.randint(len(x), (p["minibatch"],), generator=generator)
            optimizer.zero_grad(set_to_none=True)
            loss = (x[ids] @ delta - y[ids]).square().sum(dim=1).mean() + (delta * (penalty @ delta)).sum()
            loss.backward()
            optimizer.step()
            if step in p["selection_checkpoints"]:
                with torch.no_grad():
                    score = float((x @ delta - y).square().sum(dim=1).mean() + (delta * (penalty @ delta)).sum())
                row = {"construction_objective": score, "step": step, "lr": lr, "seconds": time.perf_counter() - start}
                outcomes.append(row)
                key = score, step, lr
                if best is None or key < best[0]:
                    best = key, row, delta.detach().clone()
    return best[2], best[1], outcomes


def run(args):
    if torch.get_num_threads() != 2 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Expected two CPU threads and one inter-op thread")
    if os.name != "nt" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run cluster model evaluation on a Slurm compute node")
    p = read(PROTOCOL)
    selection = read(args.decision)
    if selection["protocol_sha256"] != digest(HERE / "class_transport_protocol.json") or selection["n_configurations"] != 36:
        raise ValueError("The E2 decision must come from the full frozen screen")
    selected = selection["selected"]
    with torch.no_grad():
        transport = Transport(args.bank, args.panel, args.runs)
        fit_start = time.perf_counter()
        if selected is None:
            active, muted = transport.fit[0], transport.mute_fit
            x = active["before_attention_image"].double()
            target = (active["after_prototypes_image"].double() - muted["after_prototypes_image"].double()) @ transport.decode
            protect, gain = gram(transport.guards), 1 / 32
        else:
            x, target, protect = transport.objective(selected["calibration"], selected["alpha"])
            gain = selected["gain"]
        weight, relative = (transport.protocol[key] for key in ("protection_weight", "relative_ridge"))
        design = gram(x)
        normal = design + weight * protect
        ridge = relative * normal.diag().mean().clamp_min(1e-12)
        penalty = weight * protect + ridge * torch.eye(len(normal), dtype=normal.dtype)
        y = gain * target
        analytical = solve(normal, x.T @ y / len(x), relative)
        fit_seconds = time.perf_counter() - fit_start
        if selected is None:
            torch.testing.assert_close(analytical, transport.reference(), rtol=1e-10, atol=1e-12)
    p["scale"] = float(y.square().mean().sqrt() / x.square().sum(dim=1).mean().sqrt().clamp_min(1e-12))
    if args.arm == "analytical":
        learned, summary, trials = analytical, None, []
        train_seconds = fit_seconds
    else:
        start = time.perf_counter()
        initial = analytical if args.arm == "warm" else torch.zeros_like(analytical)
        learned, summary, trials = fit(x, y, penalty, initial, args.seed, p)
        train_seconds = time.perf_counter() - start + (fit_seconds if args.arm == "warm" else 0)
    with torch.no_grad():
        eval_result = transport.evaluate(learned)
    result = {"bank": args.bank, "arm": args.arm, "seed": args.seed, "gain": gain,
              "construction_protocol": "original D2" if selected is None else "E2",
              "decision_sha256": digest(args.decision), "protocol_sha256": digest(PROTOCOL),
              "objective_at_analytical": float((x @ analytical - y).square().sum(dim=1).mean()
                                                + (analytical * (penalty @ analytical)).sum()),
              "selected_optimizer_trial": summary, "optimizer_trials": trials, "fit_wall_seconds": train_seconds,
              "result": eval_result}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.bank, args.arm, args.seed, eval_result["accuracy"], eval_result["checks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", choices=("60013", "60017"))
    parser.add_argument("arm", choices=("analytical", "cold", "warm"))
    parser.add_argument("seed", type=int, choices=(61901, 61909, 61927))
    parser.add_argument("decision", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--panel", type=Path, default=HERE / "placement_inputs.pt")
    run(parser.parse_args())
