"""Evaluate the previously frozen Pythia joint checkpoint on the replication cohorts."""

from inference import torch, AutoModelForCausalLM
from pilot import write
from replication_core import Host, Port, sentence_batches, text_nll, trace
from replication_data import image_sets, texts
from replication_inventory import OUTPUT
from replication_programs import Programs
from replication_study import make_tasks, pair_text, task_results
from validation import verify_archive


@torch.inference_mode()
def main():
    archive = verify_archive()
    host = Host("pythia", 14067712)
    setup = Programs()
    train, _, test = texts()
    calibration = trace(host, sentence_batches(host, train))
    port = Port(host, setup.basis, calibration)
    vocab = {"digits": setup.vision.digit_ids, "boolean": setup.scope.target_tokens}
    task = make_tasks(setup, port, image_sets())
    encoded = sentence_batches(host, test)
    native, counts = text_nll(host, encoded)
    host.model = AutoModelForCausalLM.from_pretrained(
        archive, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval().requires_grad_(False)
    host.base, host.head = host.model.base_model, host.model.get_output_embeddings()
    retained, _ = text_nll(host, encoded)
    host.verify_head()
    report = {"text": pair_text(retained, native, counts),
              "tasks": task_results(host, task, ("vision", "scope"), vocab),
              "checkpoint": archive.as_posix()}
    write(OUTPUT / "pythia_frozen_anchor.json", report)
    print("Original frozen Pythia on replication data", report["text"]["ppl_ratio"], flush=True)


if __name__ == "__main__":
    main()
