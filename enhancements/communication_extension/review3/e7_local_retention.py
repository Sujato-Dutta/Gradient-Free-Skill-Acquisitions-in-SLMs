"""Score local recognition and pretrained-text retention for each fixed E7 donor."""

import argparse
from contextlib import nullcontext
from pathlib import Path

from cpu_frozen_followup import require_cpu, write
from e3_accessibility import installation, load_design, retention_panels
from e5_mixed import load_pixels
from e5_supplement import rewrite
from inference import torch
from replication_inventory import digest


@torch.inference_mode()
def run(bank, panel, checkpoint):
    require_cpu()
    _, design = load_design()
    c, d2, _ = installation(bank, panel)
    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (selected["bank"], selected["checkpoint_sha256"], selected["span"]) != (
        bank, c.host.identity["sha256"], [c.span.start, c.span.stop]
    ) or set(selected["edits"]) != {"q", "v"}:
        raise ValueError("The donor is not the frozen QV checkpoint for this bank")
    edits = {"placement": None, "D2": {"v": d2.T}, "CF": {"v": c.delta.T},
             "selective": selected["edits"]}
    rasters = {domain: load_pixels(c, design, domain) for domain in ("optdigits", "mnist")}
    local = {domain: {"ids": ids, "labels": labels.tolist(), "arms": {}}
             for domain, (_, ids, labels) in rasters.items()}
    retention = {}
    for arm, delta in edits.items():
        with rewrite(c, delta) if delta else nullcontext():
            for domain, (images, _, _) in rasters.items():
                top, teacher = c.local(c.bank_labels, images)
                local[domain]["arms"][arm] = {"vocabulary_top1": top.tolist(), "teacher": teacher.tolist()}
            if arm != "D2":
                retention[arm] = {"text": retention_panels(c), "local_skills": c.skills()}
    c.host.verify_head()
    return {
        "bank": bank, "selective_checkpoint_sha256": digest(checkpoint),
        "heldout_rasters": local, "retention": retention,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank")
    cli.add_argument("panel", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write(args.output, run(args.bank, args.panel, args.checkpoint))
