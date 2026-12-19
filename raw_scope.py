"""Run the bounded lexical scope interface through stock generation."""

import argparse
import json
from pathlib import Path

from inference import AutoModelForCausalLM, AutoTokenizer, torch
from packed_scope import pack_lexical_stream


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("text", help="A marked scope expression with one @@ opening delimiter")
    args = parser.parse_args()
    metadata = json.loads((args.checkpoint / "packed_scope_layout.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    prompt = args.text if args.text.startswith(" ") else " " + args.text
    fields = [torch.tensor(metadata[key], dtype=torch.float64) for key in ("event_axes", "boundary_axes", "witness", "marker")]
    inputs = pack_lexical_stream(tokenizer([prompt], add_special_tokens=False).input_ids, set(metadata["events"]),
                                 metadata["begin"], *fields, metadata["amplitude"])
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    output = model.generate(inputs_embeds=inputs, attention_mask=torch.ones((1, 1), dtype=torch.long),
                            max_new_tokens=1, do_sample=False, pad_token_id=0)
    print(tokenizer.decode(int(output[0, -1])).strip())


if __name__ == "__main__":
    main()
