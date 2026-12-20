"""Versioned checkpoints. Only the three historical v1 formats infer defaults."""
import torch

from configs.model_config import ModelConfig
from model.transformers import ModernTransformerLM
from model.lora_integration import apply_lora
from training.files import atomic, digest


def save_checkpoint(path, payload):
    with atomic(path) as out:
        torch.save(payload, out)


def read_checkpoint(path, tok, *, metadata_only=False):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=metadata_only)
    if state.get("version", 1) not in (1, 2):
        raise ValueError("Unsupported checkpoint version")
    if state.get("version") == 2 and state["tokenizer"] != tok.fingerprint:
        raise ValueError("Checkpoint and tokenizer disagree")
    return state


def from_state(state, tok):
    if "adapter_state_dict" in state:
        raise ValueError("Supply the base model as --checkpoint and the adapter as --lora_checkpoint")
    weights = state.get("model", state)
    if "model_config" in state:
        config = ModelConfig(**state["model_config"])
    else:
        # Historical 76M checkpoints did not save the rotary convention or head count.
        config = ModelConfig(vocab_size=weights["token_emb.weight"].shape[0],
                             n_heads=16, dropout=0.1, rope_layout="legacy")
    if config.vocab_size < len(tok):
        raise ValueError("Checkpoint vocabulary is too small")
    model = ModernTransformerLM(config)
    model.load_state_dict(weights, strict=True)
    return model


def attach(model, state, base_path):
    if state.get("base_sha256") and digest(base_path) != state["base_sha256"]:
        raise ValueError("Wrong base checkpoint for this LoRA adapter")
    model = apply_lora(model, **state["lora_config"])
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    weights = state["adapter_state_dict"]
    if set(weights) != expected:
        raise ValueError("Incomplete or incompatible adapter")
    model.load_state_dict(weights, strict=False)
    return model
