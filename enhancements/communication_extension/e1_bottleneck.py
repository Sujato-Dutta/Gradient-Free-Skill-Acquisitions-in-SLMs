"""Cross native attention, output geometry, value fit, and diagnostic injection."""

import argparse
from pathlib import Path
import time

from arr_followup import execution
from cpu_frozen_followup import require_cpu, write
from cpu_placement import HERE, prepare, source_programs, text_panels
from cpu_repair import gram, local_scores, muted_digit, protection, solve
from cpu_transport import collect, components, entries
from inference import torch
from multimodal_hosts import OUT, StudyHost, read
from multimodal_study import trace
from replication_core import sentence_batches
from replication_inventory import digest
from replication_study import active_apply, fit_bindings
from visual_pilot import load_digits


PROTOCOL = Path(__file__).with_name("protocol.json")


def spectrum(rows):
    s = torch.linalg.svdvals(rows.double() - rows.double().mean(0))
    distribution = s[s > 0] / s.sum().clamp_min(1e-12)
    return {"entropy_rank": float(torch.exp(-(distribution * distribution.log()).sum())) if len(distribution) else 0,
            "values": s.tolist()}


def rate_ratio(error, reference):
    return float(error.norm() / reference.norm().clamp_min(1e-12))


def replay(host, raster, prompt, delays, digits, labels, teacher, module=None, intervention=None):
    predictions = []
    offset = 0
    for batch in entries(host, raster, prompt, delays):
        rows = torch.arange(offset, offset + len(batch))

        def patch(_module, args):
            changed = args[0].clone()
            intervention(changed, rows)
            return (changed, *args[1:])

        handle = None if module is None else module.register_forward_pre_hook(patch)
        try:
            logits = host.head(host.forward(inputs_embeds=batch)[:, -1])
        finally:
            if handle is not None:
                handle.remove()
        predictions.append(logits.argmax(-1))
        offset += len(batch)
    ids = torch.cat(predictions).reshape(len(delays), -1)
    correct = (ids == digits[labels]).double()
    follows = (ids == digits[teacher]).double()
    return {"n": ids.numel(), "accuracy": float(correct.mean()), "teacher_agreement": float(follows.mean()),
            "accuracy_by_delay": correct.mean(1).tolist(), "agreement_by_delay": follows.mean(1).tolist(),
            "token_ids_by_delay": ids.tolist()}


@torch.inference_mode()
def run(name, bank, panel_path, output):
    require_cpu()
    start = time.perf_counter()
    p = read(PROTOCOL)["E1"]
    panel = torch.load(panel_path, weights_only=True, map_location="cpu")
    cohorts = panel["cohorts"]
    if cohorts != read(HERE / "placement_cohorts.json"):
        raise ValueError("Placement input manifest mismatch")
    path = Path("assets/vision/optdigits.tra")
    if cohorts["optdigits_train_sha256"] != digest(path):
        raise ValueError("OptDigits source mismatch")
    placement = read(HERE / "placement_protocol.json")
    places = placement["placements"]["one_block_earlier"]
    host = StudyHost(name)
    vocab = read(OUT / name / "layout.json")["vocab"]
    calibration = panel["calibration"]
    compare = text_panels(host, panel)
    src = source_programs()
    traces = trace(host, sentence_batches(host, calibration))
    port, image, axis, recoveries, grouping, programs, guards = prepare(host, src, traces, vocab, panel, places)
    pixels, labels = load_digits(path.name)
    fit_ids, eval_ids = (cohorts["digit_roles"][p[key]] for key in ("fit_role", "evaluation_role"))
    ref_ids = cohorts["digit_banks"][bank]
    cohort_hashes = cohorts["digit_raster_sha256"]
    role_hash = [{cohort_hashes[str(i)] for i in ids} for ids in (ref_ids, fit_ids, eval_ids)]
    if any(role_hash[a] & role_hash[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("E1 raster roles overlap")
    ref_labels = labels[ref_ids]
    fit_raster, test_raster = (image(pixels[ids], src.vision.mode) for ids in (fit_ids, eval_ids))
    _, digit = src.vision.programs(pixels[ref_ids], ref_labels, src.spec)
    digit["writes"] = axis[:, ref_labels].T * src.spec["gain"]
    fits, bindings, _, _ = fit_bindings(host, port, programs | {"digit": {places[1]: digit}},
                                        grouping, traces, guards, recoveries)
    historical = read(HERE / "runs" / "3712433" / f"{name}.json")
    if [fits[i][0].tolist() for i in places] != historical["results"]["one_block_earlier"][bank]["slot_indices"]:
        raise ValueError("The frozen installation did not replay")
    active_apply(recoveries, fits, bindings)
    block = host.blocks[places[1]]
    slots = fits[places[1]][0][:len(ref_ids)]
    _, attention, projection, groups = components(host)
    if groups != 1:
        raise ValueError("Shared key/value groups require tied-head analysis")
    head_width = attention.head_dim
    digits = torch.tensor(vocab["digit"])
    prompts = p["prompts"]
    delays = tuple(p["delays"])

    def activations(raster, prompt, steps):
        return collect(host, raster, prompt, steps, slots, ref_labels, True)

    fit = activations(fit_raster, prompts["fit"], (0,))
    test = activations(test_raster, prompts["evaluation"], delays)
    with muted_digit(block, slots):
        fit_mute = activations(fit_raster, prompts["fit"], (0,))
        test_mute = activations(test_raster, prompts["evaluation"], delays)
    n = len(test_raster)
    y = labels[eval_ids]
    teacher = test["vote"][:n].argmax(-1)
    fit_write = (fit["after_prototypes_image"] - fit_mute["after_prototypes_image"]).double()
    actual_write = (test["after_prototypes_image"][:n] - test_mute["after_prototypes_image"][:n]).double()
    x, test_x = (row["before_attention_image"][:count].double()
                 for row, count in ((fit, len(fit_raster)), (test, n)))
    value_spec = p["fit"]
    dot = torch.rand((24, 6), generator=torch.Generator().manual_seed(16313), dtype=torch.float64) * 2 - 1
    protected = protection(host, attention.v_proj, calibration, fit_raster, image(panel["garment_guards"], src.basis[:, 8]),
                           port.pack(src.dot.pack(dot)), 60307)
    normal = gram(x) + value_spec["text_protection_weight"] * gram(protected)

    def score(module=None, intervention=None):
        return replay(host, test_raster, prompts["evaluation"], delays, digits, y, teacher, module, intervention)

    def local():
        return local_scores(host, lambda z, marker: port.pack(z) if marker is None else image(z, marker),
                            src.vision.mode, src.basis[:, 8], src, panel, pixels[eval_ids], y, vocab)

    def residual_patch(changed, rows):
        changed[:, -1] += (value_spec["gain"] * actual_write[rows % n]).float()

    def residual_wrong(changed, rows):
        changed[:, -1] += (value_spec["gain"] * actual_write[(rows + n // 10) % n]).float()

    baseline = {"native": score(), "local": local(), "text": compare()}
    baseline["direct_residual_diagnostic"] = score(host.blocks[5].norm, residual_patch)
    baseline["wrong_image_residual_diagnostic"] = score(host.blocks[5].norm, residual_wrong)
    summary = {}
    archive_run = "3712923" if name == "babyllama" else "3712913"
    history_path = HERE / "runs" / archive_run / f"{name}-d2-{bank}.json"
    archive = read(history_path)
    old = archive["trials"][archive["selected_trial"]]["config"]
    for h in range(projection.in_features // head_width):
        span = slice(h * head_width, (h + 1) * head_width)
        out = projection.weight[:, span].T.double()
        inverse = torch.linalg.pinv(out)
        wanted = actual_write @ inverse
        targets = fit_write @ inverse
        delta = solve(normal, x.T @ targets / len(x), value_spec["relative_ridge"])
        mass = test["attention_mass"][:, h].reshape(len(delays), n)
        native = test["image_value"][:n, span]

        def value_inject(changed, rows):
            added = mass.flatten()[rows, None] * wanted[rows % n]
            changed[:, -1, span] += (value_spec["gain"] * added).float()

        def joint_oracle(changed, rows):
            changed[:, -1, span] = native[rows % n] + (value_spec["gain"] * wanted[rows % n]).float()

        def forced_attention(changed, rows):
            changed[:, -1, span] = native[rows % n]

        with torch.no_grad():
            native_rows = attention.v_proj.weight[span].clone()
            try:
                attention.v_proj.weight[span] = native_rows + (value_spec["gain"] * delta.T).float()
                permanent = score()
                if h == old["head"]:
                    permanent.update(local=local(), text=compare())
                    historical_delta = solve(gram(x) + old["protection_weight"] * gram(protected),
                                             x.T @ targets / len(x), old["ridge"])
                    attention.v_proj.weight[span] = native_rows + (old["gain"] * historical_delta.T).float()
                    historical_replay = score()
                    historical_replay["archived_correct"] = archive["selected"]["suffix"]["image"]["unrestricted"]
                    historical_replay["exact_tokens"] = sum(historical_replay["token_ids_by_delay"], []) == archive["selected"]["suffix"]["image"]["top_ids"]
                    historical_replay["local"] = local()
                    historical_replay["text"] = compare()
                    permanent["historical_replay"] = historical_replay
            finally:
                attention.v_proj.weight[span] = native_rows
        summary[str(h)] = {"native_mass_by_delay": mass.mean(1).tolist(),
                           "native_mass_quantiles": torch.quantile(mass.flatten(), torch.tensor([.1, .5, .9])).tolist(),
                           "output_projection_loss": rate_ratio(wanted @ out - actual_write, actual_write),
                           "heldout_value_fit_loss": rate_ratio(test_x @ delta - wanted, wanted),
                           "heldout_end_to_end_loss": rate_ratio(test_x @ delta @ out - actual_write, actual_write),
                           "permanent": permanent, "native_mass_value_oracle": score(projection, value_inject),
                           "forced_native_attention": score(projection, forced_attention),
                           "forced_attention_with_value_oracle": score(projection, joint_oracle)}
        print(name, bank, "head", h, "span loss", round(summary[str(h)]["output_projection_loss"], 3),
              "autonomous", round(permanent["accuracy"], 3), flush=True)
    host.verify_head()
    write(output, {"host": name, "bank": bank, "registered_head": old["head"], "delays": delays,
                   "checkpoint": host.identity, "execution": execution(), "elapsed_s": time.perf_counter() - start,
                   "hashes": {"protocol": digest(PROTOCOL), "panel": digest(panel_path), "historical_d2": digest(history_path)},
                   "fit_ids": fit_ids, "evaluation_ids": eval_ids, "labels": y.tolist(), "teacher": teacher.tolist(),
                   "write_spectrum": spectrum(fit_write), "vote_spectrum": spectrum(fit["vote"]),
                   "baseline": baseline, "heads": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("babyllama", "tinystories"))
    parser.add_argument("bank", choices=("60013", "60017"))
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    run(args.host, args.bank, args.panel, args.output)
