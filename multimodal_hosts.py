"""Source verification and causal interfaces for the four active study checkpoints."""

import importlib
import json
from pathlib import Path

from inference import CPU_IDS, torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, GenerationMixin

from pilot import write
from replication_core import Block, Host, lexical_axes
from replication_inventory import digest


ROOT = Path("assets/replication")
OUT = Path("results/multimodal")
MODELS = {
    "pythia": ("EleutherAI/pythia-14m", Path("assets/model")),
    "gptbert": ("BabyLM-community/babylm-baseline-10m-gpt-bert-causal-focus", ROOT / "gptbert"),
    "tinystories": ("roneneldan/TinyStories-33M", ROOT / "tinystories"),
    "babyllama": ("babylm/babyllama-10m-2024", ROOT / "babyllama"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(name):
    repo, path = MODELS[name]
    old = name in ("pythia", "babyllama")
    if old:
        revision = read(Path("results/replication/inventory.json"))["checkpoints"][name]["revision"]
        tree = read(ROOT / f"{name}-tree.json")
    else:
        revision = read(path / "source.json")["sha"]
        tree = read(path / "tree.json")
    file = "model.safetensors" if old else "pytorch_model.bin"
    expected = next(row for row in tree if row["path"] == file)
    if (path / file).stat().st_size != expected["size"] or digest(path / file) != expected["lfs"]["oid"]:
        raise ValueError(f"Source tensor digest mismatch for {repo}")
    return repo, revision, path, file, expected["lfs"]["oid"]


def gptbert_model(path):
    # Import the reviewed publisher implementation directly from the pinned local directory.
    implementation = importlib.import_module("assets.replication.gptbert.modeling_gpt_bert")

    class CausalGPTBERT(implementation.GPTBERTForCausalLM, GenerationMixin):
        def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    config = implementation.ModelConfig(config_file=path / "config.json")
    config.num_layers = config.num_hidden_layers
    config.use_cache = False
    config.is_decoder = True
    return CausalGPTBERT(config)


def load_weights(name):
    repo, revision, path, file, checksum = resolve(name)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    raw_native_generate = True
    stored_parameters = None
    if name == "gptbert":
        model = gptbert_model(path)
        raw_native_generate = hasattr(model.__class__.__mro__[1], "generate")
        state = torch.load(path / file, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        stored_parameters = sum(p.numel() for p in model.parameters())
        config = model.config
        config.eos_token_id, config.bos_token_id = tokenizer.eos_token_id, tokenizer.bos_token_id
        config.pad_token_id = tokenizer.pad_token_id
        model.generation_config = GenerationConfig.from_model_config(config)
        implementation_files = {file: digest(path / file) for file in
                                ("config.json", "configuration_gpt_bert.py", "modeling_gpt_bert.py")}
    else:
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        with torch.device("meta"):
            template = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
            template.tie_weights()
            stored_parameters = sum(p.numel() for p in template.parameters())
        implementation_files = {"config.json": digest(path / "config.json")}
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                   dtype=torch.float32, attn_implementation="eager")
    model.eval().requires_grad_(False)
    count = sum(p.numel() for p in model.parameters())
    if stored_parameters != count:
        raise ValueError(f"Configured and loaded parameter counts disagree for {repo}")
    names = dict(model.named_parameters(remove_duplicate=False))
    aliases = {}
    for key, value in names.items():
        aliases.setdefault(id(value), []).append(key)
    identity = {"repo": repo, "revision": revision, "sha256": checksum, "parameters": count,
                "tied_storage": [group for group in aliases.values() if len(group) > 1],
                "implementation_sha256": implementation_files, "tokenizer_sha256": digest(path / "tokenizer.json"),
                "upstream_generate_available": raw_native_generate}
    return model, tokenizer, identity


def logits(model, ids):
    return model(input_ids=ids, use_cache=False, return_dict=True).logits


def generation_audit(model, tokenizer):
    prompt = "Once upon a time, a small bird"
    prefix = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    if prefix.shape[1] < 3:
        raise ValueError("The generation smoke prompt is unexpectedly short")
    altered = prefix.clone()
    altered[:, -2:] = (altered[:, -2:] + 17) % model.config.vocab_size
    a, b = logits(model, prefix), logits(model, altered)
    torch.testing.assert_close(a[:, :-2], b[:, :-2], atol=2e-4, rtol=1e-5)
    delta = float((a[:, :-2] - b[:, :-2]).abs().max())
    manual = prefix
    for _ in range(8):
        manual = torch.cat((manual, logits(model, manual)[:, -1].argmax(dim=-1, keepdim=True)), dim=1)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    configuration = GenerationConfig(max_new_tokens=8, use_cache=False, do_sample=False,
                                     pad_token_id=pad, eos_token_id=None)
    generated = model.generate(prefix, generation_config=configuration, use_model_defaults=False,
                               attention_mask=torch.ones_like(prefix))
    torch.testing.assert_close(generated, manual)
    new = generated[0, prefix.shape[1]:].tolist()
    return {"causal_suffix_max_logit_change": delta, "greedy_matches_full_prefix": True, "steps": len(new),
            "prompt": prompt, "generated_ids": new, "continuation": tokenizer.decode(new)}


class StudyHost(Host):
    def __init__(self, name):
        self.name = name
        self.model, self.tokenizer, self.identity = load_weights(name)
        self.input, self.base = self.model.get_input_embeddings(), self.model.base_model
        self.width = self.model.config.hidden_size
        self.gated = name in ("gptbert", "babyllama")
        if name == "gptbert":
            self.head = self.model.lm_head
            self.final_norm = None
            wrappers = [Block(m, m.mlp[0], m.mlp[1], m.mlp[4], fused=True) for m in self.base.mlp_layers]
        else:
            self.head = self.model.get_output_embeddings()
            if name == "pythia":
                self.final_norm = self.base.final_layer_norm
                wrappers = [Block(b.mlp, b.post_attention_layernorm, b.mlp.dense_h_to_4h, b.mlp.dense_4h_to_h)
                            for b in self.base.layers]
            elif name == "tinystories":
                self.final_norm = self.base.ln_f
                wrappers = [Block(b.mlp, b.ln_2, b.mlp.c_fc, b.mlp.c_proj) for b in self.base.h]
            else:
                self.final_norm = self.base.norm
                wrappers = [Block(b.mlp, b.post_attention_layernorm, b.mlp.gate_proj, b.mlp.down_proj,
                                  multiplier=b.mlp.up_proj) for b in self.base.layers]
        self.blocks = dict(enumerate(wrappers[-3:], start=3))
        self.layer_indices = {i: len(wrappers) - 6 + i for i in self.blocks}
        self.initial = {i: {k: v.clone() for k, v in slot.mlp.state_dict().items()} for i, slot in self.blocks.items()}
        self.head_backup = {key: value.clone() for key, value in self.head.state_dict().items()}

    def verify_head(self):
        if any(not torch.equal(v, self.head_backup[k]) for k, v in self.head.state_dict().items()):
            raise ArithmeticError(f"Vocabulary projection changed for {self.name}")
        if any(p.requires_grad for p in self.model.parameters()):
            raise ArithmeticError(f"A parameter was enabled for gradients on {self.name}")
        if sum(p.numel() for p in self.model.parameters()) != self.identity["parameters"]:
            raise ArithmeticError(f"Parameter count changed for {self.name}")

    def forward(self, *, input_ids=None, inputs_embeds=None):
        if self.name != "gptbert":
            return self.base(input_ids=input_ids, inputs_embeds=inputs_embeds, use_cache=False).last_hidden_state
        if inputs_embeds is None:
            return self.base(input_ids=input_ids, return_dict=True).last_hidden_state
        # Only replace the word raster with fixed supplied embeddings. Keep native relative positions and all blocks.
        def substitute(_module, _args, value):
            return inputs_embeds.transpose(0, 1), value[1]

        slot = self.base.embedding.register_forward_hook(substitute)
        try:
            dummy = torch.full(inputs_embeds.shape[:2], self.bos, dtype=torch.long)
            return self.base(input_ids=dummy, return_dict=True).last_hidden_state
        finally:
            slot.remove()

    def lexical(self, tokens):
        if self.name != "gptbert":
            return lexical_axes(self, tokens)
        # Approximate the inverse of the published nonlinear readout with its fixed dense layer.
        # Evaluate the finite, predetermined candidate list only on the existing head and token identities.
        stack = self.head.nonlinearity
        linear = stack[1]
        w = linear.weight.double()
        w = w - w.mean(dim=1, keepdim=True)
        normalizer = w.square().mean().sqrt()
        inverse = torch.linalg.solve(w.T @ w + 0.08 * normalizer.square() * self.width * torch.eye(self.width), w.T)
        words = stack[-1].weight.double()
        words = words - words.mean(dim=1, keepdim=True)
        candidates = []
        for scale in (0.25, 0.5, 1.0, 2.0):
            target = torch.nn.functional.normalize(words[tokens]) * (scale * self.width ** 0.5)
            candidates.append((target - linear.bias.double()) @ inverse.T)
        candidates.append(words[tokens])
        axes = torch.stack(candidates)
        axes = torch.nn.functional.normalize(axes - axes.mean(dim=-1, keepdim=True), dim=-1)
        scores = self.head((axes * self.width ** 0.5).float())
        position = torch.arange(len(tokens))
        selected = scores[:, position, tokens].clone()
        scores[:, position, tokens] = -torch.inf
        margin = selected - scores.amax(dim=-1)
        best = margin.argmax(dim=0)
        return axes[best, position].T, margin[best, position].tolist()


@torch.inference_mode()
def audit():
    if len(CPU_IDS) != 2 or torch.get_num_threads() != 2:
        raise RuntimeError("Use exactly two logical CPU cores")
    rows = {}
    for name in MODELS:
        model, tokenizer, identity = load_weights(name)
        identity["generation"] = generation_audit(model, tokenizer)
        rows[name] = identity
        print(name, identity["parameters"], identity["generation"]["continuation"], flush=True)
    write(OUT / "inventory.json", {"cpu_ids": CPU_IDS, "models": rows})


if __name__ == "__main__":
    audit()
