"""Check the registered frozen-state replay on held-out images and question forms."""

import argparse

from arr_followup import execution, get_state, overlay
from inference import torch
from replication_inventory import digest

from data import COHORT, HERE, PROTOCOL, case_grid, images, input_groups, read, write_once
from diagnose import correct


@torch.inference_mode()
def run(name):
    host, task, *_ = get_state(name, reconstruct=False)
    overlay(host, f"{name}/joint")
    host.verify_head()
    pixels, truth = images("heldout")
    packed = task.pack_visual(pixels, task.digit_marker)
    rows = [row for row in case_grid(truth, "heldout") if row["kind"] == 0]
    clean = host.forward(inputs_embeds=packed)[:, -1]
    end = torch.empty_like(clean)
    first = torch.empty_like(clean)
    for ids, args in input_groups(host, rows, packed):
        output = host.forward(**args)
        end[ids], first[ids] = output[:, -1], output[:, 0]
    u, s, _ = torch.linalg.svd(task.modal["digit"]["writes"].T.double(), full_matrices=False)
    basis = u[:, s > s[0]*1e-6].float()
    code = clean @ basis
    stock = end @ basis
    permutation = read(COHORT)["shuffled_class_blocks"]
    donors = torch.cat([torch.arange(12*c,12*(c+1)) for c in permutation])
    same = end+(code-stock) @ basis.T
    swapped = end+(code[donors]-stock) @ basis.T
    other = clean-(code-stock) @ basis.T
    runs = {"image_only": clean,"mixed_at_image":first,"mixed_at_answer":end,
            "correct_donor":same,"wrong_class_donor":swapped,"only_other_directions":other}
    totals = {k: correct(host,x,truth,task.vocab["digit"]) for k,x in runs.items()}
    want = torch.tensor(task.vocab["digit"])[truth]
    paired = (host.head(same).argmax(1)==want).double()-(host.head(swapped).argmax(1)==want).double()
    indexes = torch.randint(len(paired), (3000,len(paired)), generator=torch.Generator().manual_seed(read(PROTOCOL)["seeds"]["bootstrap"]))
    interval = torch.quantile(paired[indexes].mean(1), torch.tensor([.025,.975], dtype=torch.float64)).tolist()
    write_once(HERE/f"{name}_heldout_transplant.json", {"cohort_sha256":digest(COHORT), "execution":execution(),
        "results":totals, "correct_minus_wrong_donor": {"delta":float(paired.mean()), "ci95":interval},
        "image_state_max_abs_difference": float((first-clean).abs().max())})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("host", choices=("babyllama","tinystories"))
    run(cli.parse_args().host)
