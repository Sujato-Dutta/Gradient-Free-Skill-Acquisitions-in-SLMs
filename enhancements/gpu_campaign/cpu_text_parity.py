"""Check complementary parity when the digit is supplied as ordinary text."""

import argparse
import json
from pathlib import Path

from arr_followup import execution
from cpu_placement import HERE
from inference import torch
from multimodal_hosts import StudyHost, read
from replication_inventory import digest


@torch.inference_mode()
def evaluate():
    path = HERE / "text_parity_protocol.json"
    p = read(path)
    host = StudyHost(p["host"])
    replies = {label: [host.tokenizer.encode(word, add_special_tokens=False) for word in p[label]]
               for label in ("yes", "no")}
    if any(len(tokens) != 1 for cases in replies.values() for tokens in cases):
        raise ValueError("The planned one-token replies must each tokenize to one ID")
    yes, no = ([tokens[0] for tokens in replies[label]] for label in ("yes", "no"))
    result = []
    for family in p["families"]:
        rows = {}
        for digit in p["digits"]:
            rows[str(digit)] = {}
            for kind, pattern in family.items():
                prompt = pattern.format(digit=digit)
                ids = host.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
                logits = host.head(host.forward(input_ids=ids)[:, -1])[0]
                top = int(logits.argmax())
                expected = "yes" if (digit % 2 == 0) == (kind == "even") else "no"
                forced = "yes" if logits[yes].max() > logits[no].max() else "no"
                answer = "yes" if top in yes else "no" if top in no else None
                rows[str(digit)][kind] = {"top_id": top, "token": host.tokenizer.decode([top]),
                                         "expected": expected, "answer": answer, "forced": forced}
        counts = {mode: sum(all(row[mode] == row["expected"] for row in outcomes.values()) for outcomes in rows.values())
                  for mode in ("answer", "forced")}
        result.append({"templates": family, "both_questions_correct": counts, "digits": rows})
    host.verify_head()
    return {"host": host.identity, "execution": execution(), "protocol_sha256": digest(path),
            "families": result, "passed": all(row["both_questions_correct"]["answer"] >= 8 for row in result)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Text-only parity", [row["both_questions_correct"] for row in result["families"]], "pass:", result["passed"])
