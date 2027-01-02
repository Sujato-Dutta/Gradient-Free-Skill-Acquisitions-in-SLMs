"""Load the original communication bundles and audit a recovered input interface."""

import argparse
from pathlib import Path

from autonomous_vision import pack_pixels
from cpu_class_transport import answer_scores
from cpu_frozen_followup import FrozenRecipient, PROTOCOL, load_bank, require_cpu, write
from cpu_placement import HERE as PRIOR, source_programs
from e3_accessibility import installation
from inference import torch
from multimodal_hosts import StudyHost, read
from multimodal_study import trace
from replication_core import Port, sentence_batches
from replication_inventory import digest
from visual_pilot import load_digits


def checked_bundle(folder, bank):
    path = folder / f"{bank}.pt"
    receipt = (folder / f"{bank}.sha256").read_text(encoding="ascii").split()
    if len(receipt) != 2 or Path(receipt[1]).name != path.name or digest(path) != receipt[0]:
        raise ValueError(f"The original bundle does not match its checksum: {bank}")
    return load_bank(folder, bank), receipt[0]


def reference_record(bank, bundle):
    archive = PRIOR / "runs" / str(read(PROTOCOL)["route_b_job"]) / f"{bank}.json"
    if bundle["recipient_record_sha256"] != digest(archive):
        raise ValueError("The original bundle and Route B record differ")
    record = read(archive)
    if bundle["teacher"].tolist() != record["token_ids"]["teacher"]:
        raise ValueError("The bundle's stored teacher rows disagree with Route B")
    expected_slots = record["slot_ids"]
    if bundle["slots"].tolist() != expected_slots[-1][:len(bundle["slots"])]:
        raise ValueError("The stored prototype slots differ from Route B")
    return record


def agreement(model, reference, bundle, raster):
    prompt = bundle["prompts"][0]
    delays = len(prompt["delays"])
    with model.value_edit(bundle["deltas"]["D2"]):
        _, teacher = model.local(model.bank_labels, raster)
        observed = answer_scores(model.host, raster, prompt, model.digits)[0]
        with model.permuted(1):
            switched = answer_scores(model.host, raster, prompt, model.digits)[0]
    pairs = {
        "teacher": (teacher, torch.tensor(reference["token_ids"]["teacher"])),
        "D2": (observed, torch.tensor(reference["token_ids"]["image"][:delays])),
        "D2_shift_1": (switched, torch.tensor(reference["causal_shifts"]["1"]["top_ids"][:delays])),
    }
    if any(x.shape != y.shape for x, y in pairs.values()):
        raise ValueError("Unexpected Route B shapes")
    return {key: float((x == y).double().mean()) for key, (x, y) in pairs.items()}


def recover_visual_map(normalized, raster, marker):
    """Recover the part of the pixel map identified by the saved inputs."""
    y = (raster.double() - marker.double()).reshape(len(raster), -1)
    x = normalized.double()
    u, singular, vh = torch.linalg.svd(x, full_matrices=False)
    keep = singular > 1e-5 * singular[0]
    if not keep.any():
        raise ValueError("Saved digits do not identify a visual interface")
    basis = vh[keep].T
    weights = basis @ ((u[:, keep].T @ y) / singular[keep, None])
    return weights, basis


def unit_pixels(pixels):
    return pixels / pixels.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def visual_interface(model, bundle):
    x = unit_pixels(model.pixels[bundle["image_ids"]])
    mask = torch.arange(len(x)) % 5 != 0
    if not mask.any() or mask.all():
        raise ValueError("Visual interface validation requires a reserved subset")
    marker = bundle["marker"]
    mapping, basis = recover_visual_map(x[mask], bundle["raster"][mask], marker)

    def pack(pixels, weights, space):
        values = unit_pixels(pixels).double()
        unexplained = values - (values @ space) @ space.T
        if (unexplained.norm(dim=-1) > 1e-6).any():
            raise ValueError("Raster falls outside the span of the archived inputs. Use the original port.")
        return (marker.double() + (values @ weights).unsqueeze(1)).float()

    predicted = pack(model.pixels[bundle["image_ids"]][~mask], mapping, basis)
    old = bundle["raster"][~mask]
    torch.testing.assert_close(predicted, old, rtol=0, atol=1e-4)
    max_error = float((predicted - old).abs().max())
    mapping, basis = recover_visual_map(x, bundle["raster"], marker)

    def image(pixels, mode):
        if not torch.equal(mode, model.source.vision.mode):
            raise ValueError("The recovered digit map covers only the original digit mode")
        return pack(pixels, mapping, basis)

    return image, {"interface": "digit_map_estimated_from_original_packed_rasters",
                   "packing_holdout_max_absolute_error": max_error,
                   "packing_holdout_count": int((~mask).sum()),
                   "packing_source_rank": basis.shape[1]}


@torch.inference_mode()
def restore_original(bank, folder, panel, *, retention=False, sidecar=None):
    bundle, checksum = checked_bundle(folder, bank)
    reference = reference_record(bank, bundle)
    model = FrozenRecipient(bundle, retention=retention)
    model.source = source_programs()
    model.pixels, model.labels = load_digits("optdigits.tra")
    if digest(Path("assets/vision/optdigits.tra")) != read(
            PRIOR / "confirmation_cohorts.json")["training_source_sha256"]:
        raise ValueError("The original OptDigits source changed")
    if not torch.equal(model.labels[bundle["image_ids"]], bundle["truth"]):
        raise ValueError("Original image order differs from the bundle")
    if sidecar is None:
        model.image, port = visual_interface(model, bundle)
    else:
        saved = torch.load(sidecar, map_location="cpu", weights_only=True)
        if saved["source_sha256"] != bundle["source_sha256"] or saved["bundle_sha256"] != checksum:
            raise ValueError("The stored interface belongs to a different compiled installation")
        carrier = Port.__new__(Port)
        for attr in ("map", "scale", "homogeneous", "homogeneous_scale"):
            setattr(carrier, attr, saved["port"][attr])
        model.pack = carrier.pack
        model.image = lambda raster, mode: model.pack(pack_pixels(raster, model.source.vision.pixels, mode))
        port = {"interface": "exact_original_port", "port_sha256": digest(sidecar)}
    saved_agreement = agreement(model, reference, bundle, bundle["raster"])
    restored = model.image(model.pixels[bundle["image_ids"]], model.source.vision.mode)
    if sidecar is not None:
        torch.testing.assert_close(restored, bundle["raster"], rtol=0, atol=1e-4)
        port["packing_max_absolute_error"] = float((restored - bundle["raster"]).abs().max())
    restored_agreement = agreement(model, reference, bundle, restored)
    model.delta = bundle["deltas"]["CF"]
    model.panel = torch.load(panel, map_location="cpu", weights_only=True)
    model.ids = bundle["image_ids"]
    model.slot_ids = reference["slot_ids"]
    model.host.verify_head()
    receipt = {
        **port, "bank": bank, "original_bundle_sha256": checksum,
        "source_record_sha256": bundle["recipient_record_sha256"],
        "original_token_replay": restored_agreement["D2"],
        "stored_input_replay": saved_agreement, "recovered_interface_replay": restored_agreement,
        "eligible": min(*saved_agreement.values(), *restored_agreement.values()) >= 0.999,
    }
    return model, bundle["deltas"]["D2"], receipt


@torch.inference_mode()
def export_original_port(bank, folder, panel, output):
    """Export the complete port only when the original runtime reproduces the bundle."""
    bundle, checksum = checked_bundle(folder, bank)
    model, d2, _ = installation(bank, panel)
    torch.testing.assert_close(model.raster, bundle["raster"], rtol=0, atol=0)
    torch.testing.assert_close(d2, bundle["deltas"]["D2"], rtol=0, atol=0)
    torch.testing.assert_close(model.delta, bundle["deltas"]["CF"], rtol=0, atol=0)
    for layer, state in bundle["mlp"].items():
        compiled = model.host.blocks[layer].mlp.state_dict()
        torch.testing.assert_close(compiled, state, rtol=0, atol=0)
    port = model.pack.__self__
    value = {"bundle_sha256": checksum, "source_sha256": bundle["source_sha256"],
             "port": {name: getattr(port, name) for name in ("map", "scale", "homogeneous", "homogeneous_scale")}}
    with output.open("xb") as stream:
        torch.save(value, stream)


@torch.inference_mode()
def export_shared_port(folder, panel_path, output):
    """Recompute the bank-independent original input port and check every archive."""
    protocol = read(PROTOCOL)
    source = source_programs()
    panel = torch.load(panel_path, map_location="cpu", weights_only=True)
    if panel["cohorts"] != read(PRIOR / "placement_cohorts.json"):
        raise ValueError("Calibration panel does not match the original cohort manifest")
    host = StudyHost(protocol["host"])
    places = read(PRIOR / "placement_protocol.json")["placements"]["one_block_earlier"]
    print("Collecting native calibration states for the historical input port", flush=True)
    native = trace(host, sentence_batches(host, panel["calibration"]))
    port = Port(host, source.basis, {layer: native[layer] for layer in places})
    pixels, labels = load_digits("optdigits.tra")
    marker = port.pack(pack_pixels(torch.zeros_like(pixels[:1]), source.vision.pixels, source.vision.mode))
    carrier = {key: getattr(port, key) for key in ("map", "scale", "homogeneous", "homogeneous_scale")}
    for bank in protocol["banks"]:
        bundle, checksum = checked_bundle(folder, bank)
        if bundle["source_sha256"] != host.identity["sha256"] or bundle["places"] != places:
            raise ValueError(f"Archive {bank} uses a different host or placement")
        if bundle["execution"]["torch"] != str(torch.__version__):
            raise ValueError("The shared port export requires the original PyTorch build")
        reference_record(bank, bundle)
        ids = bundle["image_ids"]
        if not torch.equal(labels[ids], bundle["truth"]):
            raise ValueError(f"Archive {bank} uses a different raster order")
        packed = port.pack(pack_pixels(pixels[ids], source.vision.pixels, source.vision.mode))
        torch.testing.assert_close(packed, bundle["raster"], rtol=0, atol=0)
        torch.testing.assert_close(marker, bundle["marker"], rtol=0, atol=0)
        value = {"bundle_sha256": checksum, "source_sha256": host.identity["sha256"], "port": carrier}
        with (output / f"{bank}.pt").open("xb") as stream:
            torch.save(value, stream)
        print(f"Bank {bank} matches the original packed rasters and marker bit for bit", flush=True)
    host.verify_head()


def main(args):
    require_cpu()
    if args.export_shared_port:
        export_shared_port(args.bundles, args.panel, args.output)
        return
    if args.export_port:
        export_original_port(args.bank, args.bundles, args.panel, args.output)
        return
    _, _, result = restore_original(args.bank, args.bundles, args.panel, sidecar=args.sidecar)
    write(args.output, result)
    if not result["eligible"]:
        raise SystemExit("Original replay gate failed. See the retained agreement report.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank")
    cli.add_argument("bundles", type=Path)
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--export-port", action="store_true")
    mode.add_argument("--export-shared-port", action="store_true")
    mode.add_argument("--sidecar", type=Path)
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    main(cli.parse_args())
