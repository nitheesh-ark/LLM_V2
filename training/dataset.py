"""Treat all pretraining shards as one contiguous stream per split."""
from bisect import bisect_right

import numpy as np
import torch


class TokenChunkDataset:
    def __init__(self, arrays, seq_len):
        self.parts = [a for a in arrays if len(a)]
        self.ends = np.cumsum([len(a) for a in self.parts]).tolist()
        self.seq_len = seq_len
        if not self.ends or self.ends[-1] <= seq_len:
            raise ValueError("Insufficient tokens for this split. Prepare more documents.")

    def __len__(self):
        return (self.ends[-1] - 1) // self.seq_len

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        pos = idx * self.seq_len
        i = bisect_right(self.ends, pos)
        offset = pos - (self.ends[i-1] if i else 0)
        needed = self.seq_len + 1
        parts = []
        while needed:
            part = self.parts[i][offset:offset+needed]
            parts.append(part)
            needed -= len(part)
            i += 1
            offset = 0
        ids = torch.from_numpy(np.concatenate(parts).astype(np.int64))
        return ids[:-1], ids[1:]
