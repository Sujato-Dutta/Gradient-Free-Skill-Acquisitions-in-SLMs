"""Run the frozen Ai2 study with the local-only parts of the published runtime.

The upstream utility module eagerly imports data, logging, and cloud packages.
The decoder and tokenizer classes only require its original configuration enum
when loaded from the verified local Hugging Face files.
"""

import argparse
import ast
import runpy
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType


ROOT = Path("assets/replication/runtime").resolve()


def narrow_utilities():
    path = ROOT / "olmo" / "util.py"
    module = ModuleType("olmo.util")
    module.__file__ = str(path)
    module.Enum = Enum
    parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    definition, = [node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == "StrEnum"]
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), vars(module))
    sys.modules["olmo.util"] = module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "sensitivity", "study", "reasoning"))
    args = parser.parse_args()
    narrow_utilities()
    if args.stage == "check":
        from inference import torch
        from replication_core import Host
        with torch.inference_mode():
            host = Host("datadecide", 76394880)
            ids = torch.tensor([[1, 234, 406]])
            actual = host.head(host.forward(input_ids=ids))
            expected = host.model(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(host.forward(inputs_embeds=host.input(ids)), host.forward(input_ids=ids))
            host.verify_head()
            print("DataDecide exact count and native token/embedding logits verified", tuple(actual.shape))
        return
    if args.stage == "reasoning":
        from replication_reasoning_cached import main as cached_reasoning
        sys.argv = ["replication_reasoning_cached.py", "datadecide"]
        try:
            cached_reasoning()
        except (AssertionError, AttributeError, RuntimeError, ValueError) as error:
            print(f"Using the uncached frozen evaluator after a cache error: {error}", flush=True)
            sys.argv = ["replication_vision_reasoning", "run", "--model", "datadecide"]
            runpy.run_module("replication_vision_reasoning", run_name="__main__")
        return
    script, *arguments = {
        "sensitivity": ("replication_sensitivity", "datadecide"),
        "study": ("replication_study", "run", "--model", "datadecide"),
    }[args.stage]
    sys.argv = [script, *arguments]
    runpy.run_module(script, run_name="__main__")


if __name__ == "__main__":
    main()
