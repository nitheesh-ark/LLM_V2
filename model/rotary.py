import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len, base=10000, layout="paired"):
        super().__init__()
        if dim % 2 or layout not in ("paired", "legacy"):
            raise ValueError("Invalid RoPE layout or dimension")
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        phase = torch.outer(torch.arange(max_seq_len).float(), inv)
        # Only old checkpoints use the historical mismatch between phases and pairs.
        angles = (phase.repeat_interleave(2, dim=-1) if layout == "paired"
                  else torch.cat((phase, phase), dim=-1))
        self.register_buffer("cos_cached", angles.cos()[None, None], persistent=False)
        self.register_buffer("sin_cached", angles.sin()[None, None], persistent=False)

    def forward(self, q, k):
        length = q.size(-2)
        cos = self.cos_cached[:, :, :length].to(q.dtype)
        sin = self.sin_cached[:, :, :length].to(q.dtype)

        def rotate(x):
            pairs = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1)
            return x * cos + pairs.flatten(-2) * sin

        return rotate(q), rotate(k)
