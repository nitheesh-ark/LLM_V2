from dataclasses import dataclass

@dataclass
class TrainConfig:
    token_folder: str = "./fineweb_tokens"
    batch_size: int = 4
    micro_batch_size: int = 1
    max_iters: int = 20000
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 2000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    log_interval: int = 10
    checkpoint_interval: int = 1000
    device: str = "cuda"
    context_length = 512
    ckpt_dir = "./checkpoints"
