import os
import gc
import numpy as np
import psutil
from pathlib import Path
from datasets import load_dataset

from tokenizer.tokenizer import Tokenizer  # your tokenizer class

# =========================================================
# CONFIG
# =========================================================
CHUNK_TOKENS = 1_000_000        # ~100M tokens per chunk
MAX_CHUNKS = 1                # 10 chunks ≈ 1B tokens
DTYPE = np.int32

OUT_DIR = Path("/content/drive/MyDrive/fineweb_tokens")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# HuggingFace timeout safety
os.environ["HF_HUB_READ_TIMEOUT"] = "60"
os.environ["HF_HUB_CONNECT_TIMEOUT"] = "60"

# =========================================================
# RAM MONITOR
# =========================================================
_process = psutil.Process(os.getpid())

def log_ram(prefix=""):
    mem = _process.memory_info().rss / (1024 ** 3)
    print(f"🧠 {prefix} RAM: {mem:.2f} GB", flush=True)

# =========================================================
# INIT
# =========================================================
print("🔹 Initializing tokenizer...")
tokenizer = Tokenizer()
log_ram("startup")

# Resume from existing chunks
existing_chunks = sorted(OUT_DIR.glob("chunk_*.npy"))
chunk_id = len(existing_chunks)

if chunk_id >= MAX_CHUNKS:
    print("✅ All chunks already exist. Nothing to do.")
    exit()

print(f"🔁 Resuming from chunk {chunk_id}")

print("📡 Loading FineWeb stream...")
dataset = load_dataset(
    "HuggingFaceFW/fineweb",
    split="train",
    streaming=True
)

# =========================================================
# BUILD CHUNKS
# =========================================================
buffer = []
total_tokens = 0

for sample in dataset:
    if chunk_id >= MAX_CHUNKS:
        break

    text = sample.get("text", "")
    if not text:
        continue

    token_ids = tokenizer.encode(text)

    for tok in token_ids:
        buffer.append(tok)
        total_tokens += 1

        if len(buffer) == CHUNK_TOKENS:
            log_ram(f"before save chunk {chunk_id}")

            arr = np.asarray(buffer, dtype=DTYPE)
            out_file = OUT_DIR / f"chunk_{chunk_id:03d}.npy"
            np.save(out_file, arr)

            print(
                f"✅ Saved chunk_{chunk_id:03d} | "
                f"{arr.shape[0]:,} tokens | "
                f"{arr.nbytes / (1024**3):.2f} GB"
            )

            buffer.clear()
            del arr
            gc.collect()

            log_ram(f"after save chunk {chunk_id}")

            chunk_id += 1

print("🏁 Token chunking complete.")
print(f"📦 Total chunks built: {chunk_id}")
print(f"📊 Total tokens processed (approx): {total_tokens:,}")
