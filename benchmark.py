"""Measure the real training step with temporary random weights. No checkpoint writes."""
import argparse
import time
import torch

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig
from model.transformers import ModernTransformerLM
from training.training import precision_for, optimizer_for


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    args = p.parse_args()
    if min(args.steps, args.micro_batch_size) <= 0 or not torch.cuda.is_available():
        p.error("Use a CUDA device and positive sizes")
    cfg = ModelConfig()
    train = TrainConfig()
    device = torch.device("cuda")
    precision = precision_for(device, args.precision)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
    torch.manual_seed(train.seed)
    model = ModernTransformerLM(cfg).to(device)
    opt = optimizer_for(model, train)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    tokens = torch.randint(0, cfg.vocab_size, (args.micro_batch_size, cfg.context_len + 1), device=device)
    for i in range(args.steps + 5):
        if i == 5:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=precision != "fp32"):
            logits = model(tokens[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train.grad_clip)
        scaler.step(opt)
        scaler.update()
        del logits
    torch.cuda.synchronize()
    rate = args.steps * args.micro_batch_size * cfg.context_len / (time.perf_counter() - start)
    print(f"{precision}  {rate:.0f} tokens/s  peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
