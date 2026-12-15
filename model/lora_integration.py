import torch.nn as nn

from .lora import LoRALinear


def apply_lora(
    model,
    rank=8,
    alpha=16,
    dropout=0.05
):

    # Freeze entire pretrained model
    for param in model.parameters():
        param.requires_grad = False

    total_adapters = 0


    ''' fetching two main components in attatin mech which is qkv and the linear transfer layer '''

    for block in model.blocks:

        attention = block.attn

        
        attention.qkv = LoRALinear(
            attention.qkv,
            rank=rank,
            alpha=alpha,
            dropout=dropout
        )

        
        attention.out_proj = LoRALinear(
            attention.out_proj,
            rank=rank,
            alpha=alpha,
            dropout=dropout
        )

        total_adapters += 2


    ''' ai code  '''

    # it helps in counting the parameters of model
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nLoRA Integration Complete")
    print("-------------------------")

    print("Adapters:", total_adapters)

    print("Trainable parameters:", f"{trainable:,}")

    print("Total parameters:", f"{total:,}")

    print(
        "Trainable percentage:",
        f"{100 * trainable / total:.4f}%"
    )

    '''   ai code end   '''

    return model