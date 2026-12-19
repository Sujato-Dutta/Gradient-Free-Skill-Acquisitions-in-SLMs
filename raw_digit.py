"""Run a checkpoint on a JSON 8-by-8 raster using ordinary greedy generation."""

import argparse
import json
from pathlib import Path

from inference import AutoModelForCausalLM, AutoTokenizer, torch

from autonomous_vision import pack_pixels


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("pixels", type=Path, help="JSON array containing 8 rows of 8 finite nonnegative intensities")
    args = parser.parse_args()
    layout = json.loads((args.checkpoint / "raw_pixel_layout.json").read_text(encoding="utf-8"))
    image = torch.tensor(json.loads(args.pixels.read_text(encoding="utf-8")), dtype=torch.float32)
    if image.shape != (layout["height"], layout["width"]) or not image.isfinite().all() or (image < 0).any():
        raise ValueError("Expected a finite, nonnegative 8-by-8 raster")
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    pixel_input = pack_pixels(image.reshape(1, -1), torch.tensor(layout["coordinates"]), torch.tensor(layout["marker"]))
    output = model.generate(inputs_embeds=pixel_input, attention_mask=torch.ones((1, 1), dtype=torch.long),
                            max_new_tokens=1, do_sample=False, pad_token_id=0)
    print(tokenizer.decode(int(output[0, -1])).strip())


if __name__ == "__main__":
    main()
