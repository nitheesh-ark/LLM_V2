"""Inspect the prepared splits without initiating any training."""
import argparse
from pathlib import Path

from tokenizer.tokenizer import Tokenizer
from training.dataloader import load_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/chat"))
    args = p.parse_args()
    tok = Tokenizer()
    train, val, _ = load_data(args.data, tok, 512, "full")
    print("Training and validation rows", len(train), len(val))
    x, y = train[0]
    print("Input", tok.bpe.decode(x.tolist(), skip_special_tokens=False))
    print("Supervised tokens", tok.bpe.decode(y[y != -100].tolist(), skip_special_tokens=False))


if __name__ == "__main__":
    main()
