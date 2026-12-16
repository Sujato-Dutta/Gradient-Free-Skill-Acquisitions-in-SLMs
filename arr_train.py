"""Matched gradient baselines and fixed-width GPT-BERT intervention controls."""

import argparse
import math
import os
import time

from inference import torch
from torch import nn
from torch.nn.utils import parametrize

from arr_followup import (ADAM_LR, ADAM_STEPS, KL_WEIGHT, MODELS, RESULTS, execution,
                          freeze_protocol, get_state, logp, metric_summary, overlay, primary, slim_text)
from multimodal_data import retention_data
from multimodal_gptbert_lowering import centered_fit, new_apparel
from multimodal_retention import cohort as gum_cohort, document_ratio
from multimodal_robustness import matched_banks
from multimodal_study import fit
from pilot import write
from replication_core import sentence_batches, text_inputs, text_nll
from replication_export import changed_tensors, save_overlay
from replication_study import active_apply, task_metrics


class IndexedWeights(nn.Module):
    """During training, expose only selected tensor entries to the optimizer."""

    def __init__(self, indices, values, dim):
        super().__init__()
        self.register_buffer("indices", indices)
        self.values = nn.Parameter(values.clone())
        self.dim = dim

    def forward(self, weight):
        return weight.index_copy(self.dim, self.indices, self.values)


def register(host, selected, cold, gen):
    indexed = []

    def attach(module, field, indices, dim, noise_scale):
        original = getattr(module, field)
        rows = original.detach().index_select(dim, indices).clone()
        if cold:
            scale = max(float(rows.std(unbiased=False)), .001)
            rows = torch.randn(rows.shape, dtype=rows.dtype, generator=gen) * (scale * noise_scale)
        patch = IndexedWeights(indices, rows, dim)
        parametrize.register_parametrization(module, field, patch)
        indexed.append((module, field, patch))

    for layer, plan in selected.items():
        slots = plan[0]
        block = host.blocks[layer]
        if block.fused:
            attach(block.entry, "weight", torch.cat((slots, slots+block.reads.shape[0])), 0, 1.)
        else:
            attach(block.entry, "weight", slots, 1 if block.transpose else 0, 1.)
            if block.entry.bias is not None:
                attach(block.entry, "bias", slots, 0, 0.)
            else:
                attach(block.multiplier, "weight", slots, 0, 1.)
        attach(block.out, "weight", slots, 0 if block.transpose else 1, .04)
    return indexed


def samples(task):
    bank = matched_banks()
    result = {mode: (task.pack_visual(pixels, task.digit_marker if mode == "digit" else task.garment_marker), labels)
              for mode, (pixels, labels) in bank.items()}
    gen = torch.Generator().manual_seed(16313)
    operands = torch.rand((24, 6), generator=gen, dtype=torch.float64)*2-1
    result["dot"] = task.port.pack(task.source.dot.pack(operands)), ((operands[:, :3]*operands[:, 3:]).sum(1)>0).long()
    return result


def fixed_text_logits(host, strings):
    ids, _ = text_inputs(host, strings)
    lengths = torch.tensor(list(map(len, strings)))
    rows = torch.arange(len(strings)).repeat_interleave(2)
    cols = torch.stack(((lengths-1)//3, 2*(lengths-1)//3), dim=1).flatten()
    return host.head(host.forward(input_ids=ids)[rows, cols])


@torch.no_grad()
def assess(host, task, training, guard, before, counts):
    results = {key: task_metrics(host, inputs, truth, task.vocab[key]) for key, (inputs, truth) in training.items()}
    macro = sum(value["greedy"]["correct"]/value["greedy"]["n"] for value in results.values())/len(results)
    after, _ = text_nll(host, guard)
    return {"prototype_accuracy": macro, "calibration": slim_text(after, before, counts)}


def initialize(host, selected, recovery, compiled, cold):
    if os.environ.get("WSP_ARR_PORTABLE") != "1":
        active_apply(recovery, selected, None if cold else compiled)
        return
    original = {}
    for layer in selected:
        block = host.blocks[layer]
        modules = [block.entry] + ([block.multiplier] if block.multiplier is not None else [])
        original[layer] = (block.reads.clone(), [(module, {k: v.clone() for k, v in module.state_dict().items()})
                                                 for module in modules])
    overlay(host, f"{host.name}/joint")
    for layer, (reads, weights) in original.items():
        block = host.blocks[layer]
        expected = set(selected[layer][0].tolist())
        actual = set((block.reads != reads).any(dim=1).nonzero().flatten().tolist())
        if actual != expected:
            raise ArithmeticError(f"Portable allocator selected different slots for {host.name}/{layer}")
        if cold:
            for module, state in weights:
                module.load_state_dict(state)
            block.writes[:, selected[layer][0]] = 0


def baseline(name, initialization=None):
    with torch.no_grad():
        host, task, recovery, calibration, text_batches, held = get_state(name)
        selected, compiled, _, _, _, _ = fit(host, task, "joint", calibration, recovery)
        training = samples(task)
        before, count = text_nll(host, text_batches)
        native_held, held_count = text_nll(host, held)
        sentences = [line for batch in text_batches for line in batch]
        teachers = torch.cat(logp(host, text_batches)).reshape(len(sentences), 2, -1)
    for kind in ([initialization] if initialization else ("random_slots", "analytic_slots")):
        path = RESULTS/name/f"gradient_{kind}.json"
        if path.exists():
            continue
        time_start = time.perf_counter()
        best, best_key, curves = None, None, []
        for lr in ADAM_LR:
            with torch.no_grad():
                host.reset()
                initialize(host, selected, recovery, compiled, cold=kind == "random_slots")
            gen = torch.Generator().manual_seed(27533)
            params = register(host, selected, kind == "random_slots", gen)
            optimizer = torch.optim.AdamW([patch.values for _, _, patch in params], lr=lr, weight_decay=0.)
            for step in range(max(ADAM_STEPS)+1):
                if step in (0, *ADAM_STEPS):
                    result = assess(host, task, training, text_batches, before, count)
                    upper = result["calibration"]["ci95"][1]
                    feasible = upper <= 1.05
                    key = (feasible, result["prototype_accuracy"] if feasible else -upper, -upper)
                    trial = {"lr": lr, "step": step, "calibration_feasible": feasible, **result}
                    curves.append(trial)
                    if all(math.isfinite(x) for x in key) and (best_key is None or key > best_key):
                        best_key = key
                        best = (trial, [patch.values.detach().clone() for _, _, patch in params])
                    print(f"{name} {kind} lr={lr} step={step} PPL upper {upper:.4g} task {result['prototype_accuracy']:.3f}", flush=True)
                if step == max(ADAM_STEPS):
                    break
                stack, target = [], []
                for mode, (px, labels) in training.items():
                    indices = torch.randint(len(labels), (6,), generator=gen)
                    stack.append(px[indices])
                    target.append(torch.tensor(task.vocab[mode])[labels[indices]])
                modal = host.head(host.forward(inputs_embeds=torch.cat(stack))[:, -1])
                task_loss = torch.nn.functional.cross_entropy(modal, torch.cat(target))
                choices = torch.randint(len(sentences), (2,), generator=gen).tolist()
                log_teacher = teachers[choices].flatten(0, 1)
                log_student = fixed_text_logits(host, [sentences[j] for j in choices]).log_softmax(dim=-1)
                penalty = (log_teacher.exp()*(log_teacher-log_student)).sum(dim=-1).mean()
                objective = task_loss + KL_WEIGHT * penalty
                if not bool(torch.isfinite(objective)):
                    break
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_([patch.values for _, _, patch in params], 1.0)
                optimizer.step()
            for module, field, _ in params:
                parametrize.remove_parametrizations(module, field)
        if best is None:
            raise RuntimeError(f"No finite gradient baseline snapshot for {name} {kind}")
        selection, values = best
        with torch.no_grad():
            host.reset()
            initialize(host, selected, recovery, compiled, cold=kind == "random_slots")
            params = register(host, selected, False, torch.Generator().manual_seed(27533))
            for (module, field, patch), value in zip(params, values, strict=True):
                patch.values.copy_(value)
                parametrize.remove_parametrizations(module, field)
            host.verify_head()
            after, _ = text_nll(host, held)
            result = {"selection": selection, "trials": curves, "primary": primary(host, task),
                      "held_ewt": slim_text(after, native_held, held_count),
                      "selected_slots": {str(i): fit_[0].tolist() for i, fit_ in selected.items()},
                      "seconds": time.perf_counter()-time_start, "execution": execution()}
            result["overlay"] = save_overlay(path.with_suffix(".safetensors"), changed_tensors(host))
            write(path, result)


def install_variant(host, recovery, selected, compiled, diagnostics, center, scaled):
    zero = torch.zeros((1, host.width), dtype=torch.float64)
    plans, programs = {}, {}
    for layer, binding in compiled.items():
        plans[layer] = recovery[layer].fit(len(selected[layer][0])+1)
        report = diagnostics[str(layer)]
        shrink = report["up_multiplier_scale"] if scaled else 1.
        expand = report["native_post_gate_std"]/shrink if scaled else 1.
        rows = [(read, bias, writes*expand, multiplier*shrink) for read, bias, writes, multiplier in binding]
        guard = -torch.cat([row[2] for row in rows], dim=1).sum(dim=1, keepdim=True) if center else zero.T
        programs[layer] = [*rows, (zero, torch.zeros(1, dtype=torch.float64), guard, zero)]
    active_apply(recovery, plans, programs)
    if center:
        for layer, plan in plans.items():
            slots = plan[0]
            columns = host.blocks[layer].writes
            columns[:, slots[-1]] = -columns[:, slots[:-1]].double().sum(dim=1).float()
    return {key: row[0] for key, row in plans.items()}


def normalization_terms(host, selections, text_probe, apparel_probe):
    result = {}
    for probe, args in (("text", {"input_ids": text_probe}), ("apparel", {"inputs_embeds": apparel_probe})):
        seen, handles = {}, []
        for layer, slots in selections.items():
            block = host.blocks[layer]
            columns = block.writes[:, slots].double()
            eps = block.mlp.mlp[3].eps

            def hook(_module, args, layer=layer, slots=slots, columns=columns, eps=eps):
                values = args[0].double()
                sd, mean = (values.var(dim=-1, correction=0)+eps).sqrt(), values.mean(dim=-1)
                activity = values[..., slots]
                direct = (activity @ columns.T) / sd[..., None]
                mean_write = (mean / sd)[..., None] * columns.sum(dim=1)
                observed = ((activity-mean[..., None])/sd[..., None]) @ columns.T
                if not torch.allclose(direct-mean_write, observed, atol=5e-5, rtol=2e-5):
                    raise ValueError("Normalization decomposition differs from observed output")
                rms = lambda x: float(x.square().mean().sqrt())
                seen[str(layer)] = {"pre_norm_activation_rms": rms(activity), "sd_median": float(sd.median()),
                                    "direct_write_rms": rms(direct), "mean_write_rms": rms(mean_write),
                                    "installed_write_rms": rms(observed),
                                    "max_abs_column_sum": float(columns.sum(dim=1).abs().max())}

            handles.append(block.mlp.mlp[3].register_forward_pre_hook(hook))
        try:
            host.forward(**args)
        finally:
            for handle in handles:
                handle.remove()
        result[probe] = seen
    return result


@torch.inference_mode()
def gptbert_repair():
    path = RESULTS/"gptbert"/"repair_ablation.json"
    if path.exists():
        return
    host, task, recovery, calibration, batches, held = get_state("gptbert")
    train, _, _ = retention_data()
    selected, compiled, _, _, _, _ = fit(host, task, "joint", calibration, recovery)
    _, _, _, scaling = centered_fit(host, task, calibration, recovery, train)
    images, labels, _ = new_apparel()
    embed = task.pack_visual(images, task.garment_marker)
    native, tokens = text_nll(host, held)
    docs = gum_cohort()
    gum = sentence_batches(host, sum(docs.values(), []))
    gum_native, gum_tokens = text_nll(host, gum)
    outputs = {}
    variants = {"original": None, "extra_muted_slot": (False, False), "center_only": (True, False),
                "scale_only": (False, True), "center_and_scale": (True, True)}
    for label, variant in variants.items():
        host.reset()
        if variant is None:
            overlay(host, "gptbert/joint")
            slots = {key: row[0] for key, row in selected.items()}
        else:
            slots = install_variant(host, recovery, selected, compiled, scaling, *variant)
        host.verify_head()
        after, _ = text_nll(host, held)
        gum_after, _ = text_nll(host, gum)
        current_gum = document_ratio(gum_native, gum_after, gum_tokens, docs)
        outputs[label] = {"ewt": slim_text(after, native, tokens), "gum": current_gum,
                          "fresh_apparel": metric_summary(task_metrics(host, embed, labels, task.vocab["apparel"])),
                          "normalization": normalization_terms(host, slots, text_inputs(host, [batches[0][0]])[0], embed[:24])}
        print(f"GPT-BERT {label} EWT {outputs[label]['ewt']['ppl_ratio']:.4g} GUM {current_gum['ppl_ratio']:.4g}", flush=True)
    write(path, {"variants": outputs, "scaling": scaling, "execution": execution()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("gradient", "repair"))
    cli.add_argument("--model", choices=MODELS)
    cli.add_argument("--initialization", choices=("random_slots", "analytic_slots"))
    args = cli.parse_args()
    freeze_protocol()
    if args.phase == "repair":
        gptbert_repair()
    else:
        for name in ([args.model] if args.model else MODELS):
            baseline(name, args.initialization)
