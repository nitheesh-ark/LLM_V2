import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.model_config import ModelConfig


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden_dim = 4 * config.d_model

        self.w1 = nn.Linear(config.d_model, hidden_dim * 2)
        self.w2 = nn.Linear(hidden_dim, config.d_model)

    def forward(self, x):
        x_proj = self.w1(x)
        x1, x2 = x_proj.chunk(2, dim=-1)
        return self.w2(F.silu(x1) * x2)
