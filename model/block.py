import torch.nn as nn
from configs.model_config import ModelConfig
from .attention import MultiHeadAttention
from .mlp import SwiGLU


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)

        self.attn = MultiHeadAttention(config)
        self.mlp = SwiGLU(config)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x
