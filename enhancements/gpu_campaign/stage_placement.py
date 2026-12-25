"""Freeze development rows and package the two-host CPU placement pilot."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile

from arr_followup import domain_text
from inference import torch
from multimodal_broad_language import wikipedia
from multimodal_data import garment_cohorts, retention_data
from multimodal_retention import cohort as gum_cohort
from replication_data import reference_indices
from replication_inventory import digest
from visual_pilot import load_digits, sample

from stage import python_inputs


HERE = Path("enhancements/gpu_campaign")
BLUEPRINT = Path("assets/replication/arr_followup/circuit_basis.pt")


def digit_cohorts(protocol, pixels, labels):
    historical = json.loads(Path("acl_paper/repro/visual_readout_audit.json").read_text())["cohorts"]
    prior_gate = json.loads(Path("enhancements/cohorts.json").read_text())["images"]["development"]
    original = torch.tensor(json.loads(Path("results/vision/pilot.json").read_text())["gallery_indices"])
    mixed = json.loads(Path("results/validation/vision_extension.json").read_text())["mixed_bank"]["optdigits_train_ids"]
    dev = sample(labels, 9, 178913, torch.cat((original, sample(labels, 5, 252, original))))
    guard = reference_indices(labels, 80)[::4].tolist()
    excluded = set(reference_indices(labels, 160).tolist()) | set(mixed) | set(dev.tolist())
    excluded.update(sample(labels, 8, 24812, torch.cat((original, dev))).tolist())
    excluded.update(sample(labels, 12, 41136, original).tolist())
    excluded.update(historical["primary"]["ids"])
    excluded.update(row for group in prior_gate for row in group)
    excluded.update(guard)
    for count, seed in ((5, 252), (8, 97131), (13, 31014)):
        excluded.update(sample(labels, count, seed, original).tolist())

    hashes = [hashlib.sha256(bytes(row)).hexdigest() for row in (pixels * 16).to(torch.uint8).tolist()]
    used_hashes = {hashes[row] for row in excluded}

    def take(count, seed):
        rng = random.Random(seed)
        out = []
        for label in range(10):
            candidates = torch.where(labels == label)[0].tolist()
            rng.shuffle(candidates)
            selected = []
            for row in candidates:
                if hashes[row] not in used_hashes:
                    selected.append(row)
                    used_hashes.add(hashes[row])
                    if len(selected) == count:
                        break
            if len(selected) != count:
                raise ValueError(f"Insufficient unused development rasters for digit {label}")
            out.extend(selected)
        return out

    setup = protocol["development_cohorts"]
    banks = {str(seed): take(protocol["reference_sets"]["per_digit"], seed)
             for seed in protocol["reference_sets"]["seeds"]}
    roles = {key: take(setup[f"{key}_per_digit"], setup["seed"] + offset)
             for offset, key in enumerate(("construction", "pilot", "selection"))}
    recorded = {str(row): hashes[row] for group in (*banks.values(), *roles.values()) for row in group}
    return banks, roles, guard, recorded


def add_memory(archive, name, body):
    info = tarfile.TarInfo(name)
    info.size = len(body)
    archive.addfile(info, io.BytesIO(body))


def stage(path):
    protocol_path = HERE / "placement_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    pixels, labels = load_digits("optdigits.tra")
    banks, roles, guard, hashes = digit_cohorts(protocol, pixels, labels)
    calibration, ewt, _ = retention_data()
    domains = {host: domain_text(host) for host in protocol["hosts"]}
    refs, apparel_guards, apparel_cases, train_ids, test_ids = garment_cohorts()
    manifest = {"protocol_sha256": digest(protocol_path), "optdigits_train_sha256": digest(Path("assets/vision/optdigits.tra")),
                "digit_banks": banks, "digit_roles": roles, "digit_guard": guard, "digit_raster_sha256": hashes,
                "garment_train_ids": train_ids.tolist(), "garment_test_ids": test_ids.tolist(),
                "domain_ids": {host: values[1] for host, values in domains.items()}}
    panel = {"calibration": calibration, "ewt": ewt, "gum": gum_cohort(), "wiki": wikipedia(),
             "domain": {host: values[2] for host, values in domains.items()}, "cohorts": manifest,
             "garment_refs": refs, "garment_guards": apparel_guards, "garment_test": apparel_cases["clean"],
             "digit_guards": pixels[guard]}
    stream = io.BytesIO()
    torch.save(panel, stream)
    source = set(python_inputs(HERE / "cpu_placement.py"))
    # The first replay bundle already holds the dependencies imported by replay.py.
    installed = python_inputs(HERE / "replay.py")
    paths = sorted(source - installed)
    paths.extend((HERE / "cpu_placement.sbatch", protocol_path, BLUEPRINT))
    files = {p.as_posix(): p.read_bytes() for p in paths}
    files[(HERE / "placement_inputs.pt").as_posix()] = stream.getvalue()
    files[(HERE / "placement_cohorts.json").as_posix()] = (json.dumps(manifest, indent=2) + "\n").encode()
    checksums = "".join(f"{hashlib.sha256(body).hexdigest()}  {name}\n" for name, body in files.items())
    with tarfile.open(path, "x:gz") as archive:
        for name, body in files.items():
            add_memory(archive, name, body)
        add_memory(archive, "placement_inputs.sha256", checksums.encode("ascii"))
    print(f"Frozen {len(roles['pilot'])} development pilot images, two matched banks, and all text panels. {path.stat().st_size:,} bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    stage(parser.parse_args().archive)
