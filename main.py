"""Convenience CLI. Run python -m training.train --help for trainer options."""
import argparse
from dataclasses import asdict

from configs.inference_config import InferenceConfig
from inference.interactive import InferenceEngine, interactive


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["train", "test", "infer"], required=True)
    mode, rest = p.parse_known_args(argv)
    if mode.mode == "train":
        from training.train import main as train
        return train(argv=rest)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--lora_checkpoint", "--lora-checkpoint")
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--prompt", default="Hello!")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--chat", action="store_true")
    group.add_argument("--raw", action="store_true")
    group.add_argument("--interactive", action="store_true")
    for name, value in asdict(InferenceConfig()).items():
        p.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    a = p.parse_args(argv)
    engine = InferenceEngine(a.device, a.checkpoint, a.lora_checkpoint)
    if a.mode == "test":
        from testing.test import check
        return check(engine)
    opts = {name: getattr(a, name) for name in asdict(InferenceConfig())}
    if a.interactive:
        return interactive(engine, opts)
    chat = a.chat or (engine.chat_default and not a.raw)
    print((engine.chat if chat else engine.generate)(a.prompt, **opts))


if __name__ == "__main__":
    main()
