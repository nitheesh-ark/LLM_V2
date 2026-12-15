
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):

    def __init__(
        self,
        original_layer: nn.Linear,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.05
    ):
        super().__init__()

        self.original = original_layer

        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features

        self.rank = rank
        self.scaling = alpha / rank

        # Freeze original weights
        for param in self.original.parameters():
            param.requires_grad = False

        # LoRA matrices
        self.lora_A = nn.Parameter(
            torch.empty(rank, self.in_features)
        )

        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, rank)
        )

        nn.init.kaiming_uniform_(
            self.lora_A,
            a=5 ** 0.5
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        original_output = self.original(x)

        lora_output = F.linear(
            F.linear(
                self.dropout(x),
                self.lora_A
            ),
            self.lora_B
        )

        return original_output + (
            self.scaling * lora_output
        )