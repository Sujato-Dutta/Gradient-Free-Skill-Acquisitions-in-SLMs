"""Install a single locked Qwen E9 bank after the Stage A scientific gate."""

import argparse
import json
from pathlib import Path

from inference import torch

from cpu_frozen_followup import require_cpu, write
from cpu_placement import prepare, source_programs
from cpu_repair import gram, local_scores, solve
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from stage_a import QwenHost, qa_test, retrieval, text_retention, value_edit, DEV, detect_value_targets
from stage_b_plan import row_hash
from visual_pilot import load_digits


def read(path):
    return json.loads(path.read_bytes())


def checked_ids(rows, pixels, labels):
    for row in rows:
        i = row["id"]
        if row_hash(pixels[i]) != row["sha256"] or int(labels[i]) != row["label"]:
            raise ValueError("Construction row differs from its frozen manifest")
    return [row["id"] for row in rows]


@torch.inference_mode()
def install(bank, protocol_path, checkpoint_path, plan_path, primary_path, panel_path, output):
    require_cpu()
    protocol, receipt = read(protocol_path), read(checkpoint_path)
    plan, primary = read(plan_path), read(primary_path)
    if not primary.get("passed") or not all(primary.get("checks", {}).values()):
        raise ValueError("Stage A did not authorize scientific confirmation")
    if primary["protocol_sha256"] != digest(protocol_path) or plan["protocol_sha256"] != digest(protocol_path):
        raise ValueError("Stage A and Stage B use different protocols")
    if any(primary["inputs"][key] != ids for key, ids in plan["stage_a_expected_ids"].items()):
        raise ValueError("Stage A raster roles differ from the exclusion plan")
    snapshot = Path(receipt["snapshot"])
    if receipt["revision"] != protocol["revision"] or any(
        digest(snapshot / name) != sha for name, sha in receipt["sha256"].items()
    ):
        raise ValueError("Pinned model changed before Stage B")
    host = QwenHost(snapshot, protocol, receipt)
    panel = torch.load(panel_path, weights_only=True, map_location="cpu")
    if primary["inputs"]["panel_sha256"] != digest(panel_path):
        raise ValueError("Stage A and Stage B use different auxiliary data")
    x, y = load_digits("optdigits.tra")
    if primary["inputs"]["train_sha256"] != digest(Path("assets/vision/optdigits.tra")):
        raise ValueError("OptDigits construction source changed")
    rows = plan["banks"][str(bank)]
    refs, fit_ids, dev_ids = [checked_ids(rows[role], x, y) for role in ("prototype", "fit", "dev")]
    vocab = primary["placement"]["vocab"]
    digits = torch.tensor(vocab["digit"])
    native_qa = primary["native_qa"]
    compare = text_retention(host, panel)
    source = source_programs()
    traces = trace(host, sentence_batches(host, panel["calibration"][:48], batch=8))
    port, image, axis, recovery, grouping, programs, guards = prepare(
        host, source, traces, vocab, panel, (3, 4)
    )
    teachers = y[refs]
    _, digit = source.vision.programs(x[refs], teachers, source.spec)
    digit["writes"] = axis[:, teachers].T * source.spec["gain"]
    fits, bindings, gates, seconds = fit_bindings(
        host, port, programs | {"digit": {4: digit}}, grouping, traces, guards, recovery
    )
    slots = fits[4][0][:len(refs)]
    active_apply(recovery, fits, bindings)
    marker = source.vision.mode
    layer = host.base.layers[-1]
    attention = layer.self_attn
    cfg = protocol["stage_a"]
    span, states, protected, target, diagnostics = detect_value_targets(
        host, layer, image(x[fit_ids], marker), slots, cfg["delays"], panel
    )
    edit = solve(gram(states) + cfg["protection_weight"] * gram(protected),
                 states.T @ target / len(states), cfg["ridge"])
    gains = {}
    dev = image(x[dev_ids], marker)
    for gain in (0.0, *cfg["gain_grid"]):
        with value_edit(attention, span, edit * gain):
            _, outcome = retrieval(host, dev, y[dev_ids], digits, (DEV,), cfg["delays"])
        gains[gain] = outcome["acc"]
    gain = max(cfg["gain_grid"], key=lambda candidate: (gains[candidate], -candidate))

    def local():
        return local_scores(host, lambda raw, mode: port.pack(raw) if mode is None else image(raw, mode),
                            marker, source.basis[:, 8], source, panel, x[dev_ids], y[dev_ids], vocab)

    placement = {"local": local(), "retention": compare(), "qa": qa_test(host)}
    with value_edit(attention, span, edit * gain):
        active = {"local": local(), "retention": compare(), "qa": qa_test(host)}
        host.verify_head()
    record = {"bank": bank, "model": host.identity, "stage_a_sha256": digest(primary_path),
              "plan_sha256": digest(plan_path), "placement": placement, "active": active,
              "native_qa": native_qa, "development": gains, "gain": gain, "projection": diagnostics,
              "compile_seconds": seconds, "gates": gates}
    overlay = output.with_suffix(".pt")
    with overlay.open("xb") as stream:
        torch.save({
            "bank": bank, "model": host.identity, "plan_sha256": record["plan_sha256"],
            "layers": host.layer_indices, "mlp": {i: host.blocks[i].mlp.state_dict() for i in fits},
            "value_span": (span.start, span.stop), "unit_delta": edit.float(),
            "value_delta": (gain * edit).float(),
            "port": {"map": port.map, "scale": port.scale, "homogeneous": port.homogeneous,
                     "homogeneous_scale": port.homogeneous_scale},
            "slots": slots, "prototypes": torch.tensor(refs), "prototype_labels": teachers,
            "lexical_axis": axis, "lexical_gain": source.spec["gain"],
            "vocab": vocab, "development_indices": torch.tensor(dev_ids),
        }, stream)
    record["overlay_sha256"] = digest(overlay)
    write(output, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", type=int)
    for name in ("protocol", "checkpoint", "plan", "stage_a", "panel", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    install(args.bank, args.protocol, args.checkpoint, args.plan, args.stage_a, args.panel, args.output)
