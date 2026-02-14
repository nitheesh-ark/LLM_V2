import numpy as np
import torch
from torch.utils.data import Dataset


class TokenChunkDataset(Dataset):
    def __init__(self, chunk_path: str, seq_len: int):
        self.tokens = np.load(chunk_path)
        self.seq_len = seq_len

        self.total_tokens = len(self.tokens)
        self.num_samples = self.total_tokens // self.seq_len

    def __len__(self):
        return self.num_samples - 1

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len + 1

        chunk = self.tokens[start:end]

        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)

        return x, y
