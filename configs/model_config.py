from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 12
    context_len: int = 512
    dropout: float = 0.0
    rope_base: int = 10000
    tie_embeddings: bool = True
    rope_layout: str = "paired"

    def __post_init__(self):
        if self.n_heads < 1 or self.d_model % (2 * self.n_heads):
            raise ValueError("Each attention head must have an even dimension.")
        if self.rope_layout not in {"paired", "legacy"}:
            raise ValueError("Unsupported rotary layout")
        if self.context_len < 2 or self.n_layers < 1 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid model configuration")
