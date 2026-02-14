from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 50000
    d_model: int = 1024
    n_heads: int = 16
    n_layers: int = 16
    context_len: int = 512
    dropout: float = 0.1
    rope_base: int = 10000
    tie_embeddings: bool = True
