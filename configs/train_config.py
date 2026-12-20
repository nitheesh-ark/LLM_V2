from dataclasses import dataclass


@dataclass
class TrainConfig:
    # Batch is measured in sequences per optimizer update, including accumulation.
    batch_size: int = 32
    micro_batch_size: int = 4
    epochs: int = 1
    lr: float = 0.0004
    min_lr_ratio: float = 0.1
    warmup_fraction: float = 0.03
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    seed: int = 42
    precision: str = "auto"

    @classmethod
    def for_stage(cls, stage):
        if stage == "pretrain":
            return cls()
        return cls(batch_size=16, epochs=2, weight_decay=0.01,
                   lr=1e-5 if stage == "full" else 1e-4, warmup_fraction=0.05)
