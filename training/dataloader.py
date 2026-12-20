import json
from pathlib import Path
import shutil

import numpy as np
import torch

from finetuning.dataset import load_examples, pad_batch
from training.dataset import TokenChunkDataset
from training.files import atomic, digest


def load_data(root, tok, context, stage, cache=None):
    root = Path(root)
    manifest = root / "manifest.json"
    info = json.loads(manifest.read_text())
    if info.get("spec", info).get("tokenizer") != tok.fingerprint:
        raise ValueError("Data tokenizer differs from model tokenizer")
    if stage == "pretrain":
        train, val = [], []
        for item in info["chunks"]:
            src = root / item["file"]
            path = src
            if cache:
                # Keep random access off the Drive mount. Cache keys include the content hash.
                path = Path(cache) / (item["sha256"] + ".npy")
                if not path.exists() or digest(path) != item["sha256"]:
                    with src.open("rb") as source, atomic(path) as dest:
                        shutil.copyfileobj(source, dest)
            if digest(path) != item["sha256"]:
                raise ValueError(f"Bad checksum: {path}")
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            n = item["train"]
            if (arr.ndim != 1 or arr.dtype != np.uint16 or len(arr) != n + item["validation"]
                    or arr.max() >= len(tok)):
                raise ValueError(f"Invalid token shard: {path}")
            train.append(arr[:n])
            val.append(arr[n:])
        return TokenChunkDataset(train, context), TokenChunkDataset(val, context), digest(manifest)
    splits = []
    for name in ("train", "validation"):
        path = root / f"{name}.jsonl"
        if digest(path) != info[name]["sha256"]:
            raise ValueError(f"Changed SFT split: {name}")
        splits.append(load_examples(path, tok, context))
    return *splits, digest(manifest)


def order(size, seed, epoch):
    # A private generator leaves dropout RNG untouched during resume.
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch))


def batches(data, indices, micro, pad_id):
    for start in range(0, len(indices), micro):
        yield pad_batch([data[int(i)] for i in indices[start:start+micro]], pad_id)
