from torch import nn
from .lora import LoRALinear


def apply_lora(model, rank=8, alpha=16, dropout=0.05, targets=("qkv", "out_proj"),
               special_start=None):
    """Defaults keep compatibility with the original attention-only adapters."""
    if not targets or not set(targets) <= {"qkv", "out_proj", "w1", "w2"} or rank <= 0:
        raise ValueError("Invalid LoRA targets or rank")
    model.requires_grad_(False)
    for block in model.blocks:
        for name in dict.fromkeys(targets):
            owner = block.attn if name in ("qkv", "out_proj") else block.mlp
            layer = getattr(owner, name)
            setattr(owner, name, LoRALinear(layer, rank, alpha, dropout).to(layer.weight))
    if special_start is not None:
        if not model.config.tie_embeddings or not 0 <= special_start <= model.config.vocab_size - 6:
            raise ValueError("Chat row adaptation requires a tied vocabulary with six chat IDs")
        model.special_start = special_start
        model.special_delta = nn.Parameter(model.token_emb.weight.new_zeros(6, model.config.d_model))
    return model
