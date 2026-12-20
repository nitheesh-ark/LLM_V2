import math
import torch
import torch.nn as nn
from configs.model_config import ModelConfig
from .block import TransformerBlock


class ModernTransformerLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        self.norm_final = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        self._scale_residual_projections()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(("attn.out_proj", "mlp.w2")):
                module.weight.data /= math.sqrt(2 * self.config.n_layers)

    def forward(self, idx, last_only=False):
        if idx.ndim != 2 or not 0 < idx.size(1) <= self.config.context_len:
            raise ValueError("Expected a nonempty [batch, time] input within context length")
        x = self.token_emb(idx)
        if hasattr(self, "special_delta"):
            special = idx - self.special_start
            x = x + self.special_delta[special.clamp(0, 5)] * (
                (special >= 0) & (special < 6)
            ).unsqueeze(-1)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm_final(x[:, -1:] if last_only else x)
        logits = self.lm_head(x)
        if hasattr(self, "special_delta"):
            # Mirror the six adapted input rows in the tied output projection.
            begin = self.special_start
            logits[..., begin:begin+6] += nn.functional.linear(x, self.special_delta)
        return logits
