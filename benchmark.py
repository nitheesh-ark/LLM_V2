
# benchmark_train.py

import argparse
import time
import numpy as np
import torch

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig
from model.transformers import ModernTransformerLM


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Training precision benchmark"
)

parser.add_argument(
    "--chunk",
    type=str,
    required=True,
    help="Path to training token chunk (.npy)"
)

args = parser.parse_args()


# ============================================================
# CONFIG
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if device.type != "cuda":
    raise RuntimeError("CUDA GPU is required for this benchmark.")


# Use your training configuration
batch_size = TrainConfig.batch_size
seq_len = ModelConfig.context_len

learning_rate = TrainConfig.lr
weight_decay = TrainConfig.weight_decay

print("\nRTX 5060 Transformer Training Benchmark")
print("========================================")
print(f"Device       : {torch.cuda.get_device_name(0)}")
print(f"Chunk        : {args.chunk}")
print(f"Batch size   : {batch_size}")
print(f"Sequence len : {seq_len}")
print(f"Learning rate: {learning_rate}")
print(f"Weight decay : {weight_decay}")


# ============================================================
# LOAD TRAINING CHUNK
# ============================================================

print("\nLoading training chunk...")

tokens = np.load(args.chunk)

if tokens.ndim != 1:
    raise ValueError(
        f"Expected 1D token array, got shape {tokens.shape}"
    )

tokens = tokens.astype(np.int64)

print(f"Total tokens : {len(tokens):,}")


# ============================================================
# CREATE BATCHES
# ============================================================

tokens_per_step = batch_size * seq_len

usable_tokens = (
    len(tokens) // tokens_per_step
) * tokens_per_step

num_steps = usable_tokens // tokens_per_step

if num_steps == 0:
    raise ValueError(
        "Not enough tokens for even one complete training step."
    )

print(f"Usable tokens: {usable_tokens:,}")
print(f"Training steps: {num_steps}")


def get_batch(step):
    """
    Creates a batch for next-token prediction.

    Input:
        x = tokens[t : t + seq_len]

    Target:
        y = tokens[t + 1 : t + seq_len + 1]
    """

    start = step * tokens_per_step

    end = start + tokens_per_step + 1

    data = tokens[start:end]

    x = data[:-1]
    y = data[1:]

    x = torch.from_numpy(
        x.reshape(batch_size, seq_len)
    ).to(device, non_blocking=True)

    y = torch.from_numpy(
        y.reshape(batch_size, seq_len)
    ).to(device, non_blocking=True)

    return x, y


# ============================================================
# MODEL OUTPUT HANDLER
# ============================================================

def get_logits(output):
    """
    Supports common Transformer output formats.
    """

    if isinstance(output, torch.Tensor):
        return output

    if isinstance(output, tuple):
        return output[0]

    if hasattr(output, "logits"):
        return output.logits

    raise TypeError(
        f"Unsupported model output type: {type(output)}"
    )


# ============================================================
# TRAINING BENCHMARK
# ============================================================

def benchmark_precision(name, dtype, use_autocast):
    print(f"\n{'=' * 60}")
    print(f"Running {name}")
    print(f"{'=' * 60}")

    # --------------------------------------------------------
    # Fresh model for every precision
    # --------------------------------------------------------

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    config = ModelConfig()

    model = ModernTransformerLM(config).to(device)

    model.train()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # --------------------------------------------------------
    # Warmup
    # --------------------------------------------------------

    warmup_steps = min(3, num_steps)

    print(f"Warmup steps : {warmup_steps}")
    print(f"Measured steps: {num_steps}")

    for step in range(warmup_steps):

        x, y = get_batch(step)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=dtype,
            enabled=use_autocast
        ):

            output = model(x)

            logits = get_logits(output)

            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )

        loss.backward()

        optimizer.step()

    torch.cuda.synchronize()

    # --------------------------------------------------------
    # Reset timing / VRAM statistics
    # --------------------------------------------------------

    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    final_loss = None

    # --------------------------------------------------------
    # Actual TRAINING benchmark
    # --------------------------------------------------------

    for step in range(num_steps):

        x, y = get_batch(step)

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        with torch.autocast(
            device_type="cuda",
            dtype=dtype,
            enabled=use_autocast
        ):

            output = model(x)

            logits = get_logits(output)

            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )

        # Backward pass
        loss.backward()

        # Optimizer update
        optimizer.step()

        final_loss = loss.item()

    torch.cuda.synchronize()

    end_time = time.perf_counter()

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    elapsed = end_time - start_time

    total_tokens = num_steps * tokens_per_step

    tokens_per_sec = total_tokens / elapsed

    step_time_ms = (
        elapsed / num_steps
    ) * 1000

    peak_vram_gb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    print("\nResults")
    print("----------------------------------------")
    print(f"Time          : {elapsed:.3f} sec")
    print(f"Step time     : {step_time_ms:.2f} ms")
    print(f"Tokens/sec    : {tokens_per_sec:,.0f}")
    print(f"Peak VRAM     : {peak_vram_gb:.2f} GB")
    print(f"Final loss    : {final_loss:.4f}")

    # Cleanup
    del model
    del optimizer

    torch.cuda.empty_cache()

    return {
        "name": name,
        "tokens_sec": tokens_per_sec,
        "step_ms": step_time_ms,
        "vram_gb": peak_vram_gb,
        "loss": final_loss,
    }


# ============================================================
# RUN BENCHMARKS
# ============================================================

results = []


# FP32
results.append(
    benchmark_precision(
        "FP32",
        torch.float32,
        False
    )
)


# FP16
results.append(
    benchmark_precision(
        "FP16",
        torch.float16,
        True
    )
)


# BF16
if torch.cuda.is_bf16_supported():

    results.append(
        benchmark_precision(
            "BF16",
            torch.bfloat16,
            True
        )
    )

else:

    print("\nBF16 is not supported by this CUDA device.")


# ============================================================
# FINAL REPORT
# ============================================================

print("\n\n")
print("RTX 5060 Transformer Training Benchmark")
print("========================================")

print(
    f"{'Precision':<12}"
    f"{'Tokens/sec':>15}"
    f"{'Step time':>15}"
    f"{'VRAM':>12}"
    f"{'Loss':>12}"
)

print("-" * 66)

for r in results:

    print(
        f"{r['name']:<12}"
        f"{r['tokens_sec']:>15,.0f}"
        f"{r['step_ms']:>12.2f} ms"
        f"{r['vram_gb']:>10.2f} GB"
        f"{r['loss']:>12.4f}"
    )


# ============================================================
# SPEEDUP
# ============================================================

fp32_result = next(
    r for r in results
    if r["name"] == "FP32"
)

print("\nSpeedup")
print("----------------------------------------")

for r in results:

    if r["name"] == "FP32":
        continue

    speedup = (
        r["tokens_sec"]
        / fp32_result["tokens_sec"]
    )

    print(
        f"{r['name']}: {speedup:.2f}x"
    )

print("\nBenchmark complete.")

