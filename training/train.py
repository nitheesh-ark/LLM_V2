"""Common entry point for a fresh model, continued pretraining and SFT."""
import argparse
from pathlib import Path

import torch

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig
from tokenizer.tokenizer import Tokenizer
from training.checkpoint import read_checkpoint
from training.dataloader import load_data
from training.training import Trainer


def main(stage="pretrain", argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/pretrain" if stage == "pretrain" else "data/chat"))
    p.add_argument("--out", type=Path, default=Path("runs") / stage)
    p.add_argument("--cache", type=Path, help="Fast local shard cache, e.g. /content/shards")
    p.add_argument("--init", "--checkpoint", type=Path, help="Initialize from weights, start a new schedule")
    p.add_argument("--resume", action="store_true", help="Continue this run from last.pt")
    p.add_argument("--interval", type=int, default=500, help="Updates between validations and saves")
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--val-samples", type=int, default=256)
    p.add_argument("--stop-after", type=int, help="Pause after this many additional successful updates")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    cfg = TrainConfig.for_stage(stage)
    for key in ("batch_size", "micro_batch_size", "epochs", "lr", "seed"):
        value = getattr(cfg, key)
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    p.add_argument("--precision", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    a = p.parse_args(argv)
    if a.lr <= 0 or (a.stop_after is not None and a.stop_after <= 0):
        p.error("Learning rate and optional stop count must be positive")
    for key in vars(cfg):
        if hasattr(a, key):
            setattr(cfg, key, getattr(a, key))
    tok = Tokenizer()
    config = ModelConfig()
    source = a.out / "last.pt" if a.resume else a.init
    if source:
        metadata = read_checkpoint(source, tok, metadata_only=True)
        if "model_config" in metadata:
            config = ModelConfig(**metadata["model_config"])
        del metadata
    data = load_data(a.data, tok, config.context_len, stage, a.cache)
    trainer = Trainer(cfg, tok, data, stage, a.out, torch.device(a.device), model_config=config,
                      init=a.init, resume=a.resume, interval=a.interval, val_samples=a.val_samples,
                      log_interval=a.log_interval)
    trainer.train_run(a.stop_after)


if __name__ == "__main__":
    main()
