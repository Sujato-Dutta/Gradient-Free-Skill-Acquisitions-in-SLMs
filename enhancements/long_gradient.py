"""Longer, two-thread matched gradient controls for the original installer."""

import argparse
import hashlib
import math
import time

from arr_followup import logp, primary
from arr_train import assess, fixed_text_logits, initialize, register, samples
from inference import torch
from multimodal_study import fit
from replication_core import text_nll
from torch import nn
from torch.nn.utils import parametrize

from data import read, write_once
from reviewer import HOSTS, OUT, PLAN, context, report


def is_preferred(candidate, best):
    r = candidate["calibration"]["ci95"][1]
    score = (r <= 1.05, candidate["prototype_accuracy"] if r <= 1.05 else -r, -r)
    return score if all(math.isfinite(x) for x in score) and (best is None or score > best) else None


def selected_parameters(params):
    return [p.values.detach().clone() for _, _, p in params]


def objective_step(host, task, training, teacher, sentences, generator, penalty):
    modal, labels = [], []
    for mode, (pixels, truth) in training.items():
        ix = torch.randint(len(truth), (6,), generator=generator)
        modal.append(pixels[ix])
        labels.append(torch.tensor(task.vocab[mode])[truth[ix]])
    last = host.forward(inputs_embeds=torch.cat(modal))[:, -1]
    loss = torch.nn.functional.cross_entropy(host.head(last), torch.cat(labels))
    indices = torch.randint(len(sentences), (2,), generator=generator).tolist()
    target = teacher[indices].flatten(0, 1)
    predicted = fixed_text_logits(host, [sentences[i] for i in indices]).log_softmax(dim=-1)
    return loss + penalty*(target.exp()*(target-predicted)).sum(dim=-1).mean()


def run(name, init, seed):
    record_path = OUT / name / f"long_gradient_{init}_{seed}.json"
    if record_path.exists():
        return
    start = time.perf_counter()
    spec = read(PLAN)["gradient"]
    with torch.no_grad():
        host, task, recovery, traces, train, text = context(name)
        selected, compiled, _, _, _, _ = fit(host, task, "joint", traces, recovery)
        examples = samples(task)
        native, counts = text_nll(host, train)
        sentences = [s for batch in train for s in batch]
        teacher = torch.cat(logp(host, train)).reshape(len(sentences),2,-1)
    best, key, trials = None, None, []
    cold = init == "random"
    steps = spec["evaluated_steps"]
    for lr, penalty in spec["learning_rate_and_kl"]:
        with torch.no_grad():
            host.reset()
            initialize(host, selected, recovery, compiled, cold)
        generator = torch.Generator().manual_seed(seed)
        params = register(host, selected, cold, generator)
        editable = [patch.values for _, _, patch in params]
        optimizer = torch.optim.AdamW(editable, lr=lr, weight_decay=0.)
        for step in range(steps[-1]+1):
            if step in steps:
                result = assess(host, task, examples, train, native, counts)
                current = {"lr": lr, "kl_weight": penalty, "step": step, **result}
                trials.append(current)
                better = is_preferred(current, key)
                if better is not None:
                    key, best = better, (current, selected_parameters(params))
                print(name, init, seed, lr, penalty, step, result["prototype_accuracy"],
                      result["calibration"]["ci95"][1], flush=True)
            if step == steps[-1]:
                break
            loss = objective_step(host, task, examples, teacher, sentences, generator, penalty)
            if not bool(torch.isfinite(loss)):
                trials.append({"lr": lr, "kl_weight": penalty, "step": step, "early_stop": "nonfinite"})
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(editable, 1.)
            optimizer.step()
        for module, field, _ in params:
            parametrize.remove_parametrizations(module, field)
    if best is None:
        raise RuntimeError("No finite snapshot")
    selection, values = best
    with torch.no_grad():
        host.reset()
        initialize(host, selected, recovery, compiled, cold)
        params = register(host, selected, False, torch.Generator().manual_seed(seed))
        weight_hash = hashlib.sha256()
        for (module, field, patch), saved in zip(params, values, strict=True):
            patch.values.copy_(saved)
            parametrize.remove_parametrizations(module, field)
            weight_hash.update(getattr(module, field).contiguous().numpy().tobytes())
        host.verify_head()
        output = {"initialization": init, "seed": seed, "trials": trials, "selection": selection,
                  "calibration_feasible": bool(key[0]), "tasks": primary(host, task),
                  "retention": text.compare(host), "domain_provenance": text.provenance,
                  "weight_fingerprint": weight_hash.hexdigest(), "seconds": time.perf_counter()-start}
    write_once(record_path, report(host, output, "long_gradient"))
    print(name, init, seed, "finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    parser.add_argument("initialization", choices=("random","analytical"))
    parser.add_argument("seed", type=int, choices=read(PLAN)["gradient"]["seeds"])
    args = parser.parse_args()
    run(args.host, args.initialization, args.seed)
