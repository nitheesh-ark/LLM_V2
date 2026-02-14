from torch.utils.data import DataLoader
from pathlib import Path

from .dataset import TokenChunkDataset


def build_dataloader(
    token_folder: str,
    chunk_id: int,
    seq_len: int,
    batch_size: int,
):
    chunk_path = Path(token_folder) / f"chunk_{chunk_id:03d}.npy"

    dataset = TokenChunkDataset(
        chunk_path=str(chunk_path),
        seq_len=seq_len,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        drop_last=True,
    )

    return loader

