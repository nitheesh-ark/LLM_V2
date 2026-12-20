"""Single-device trainer. A cursor advances only after a successful optimizer step."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from model.lora_integration import apply_lora
from model.transformers import ModernTransformerLM
from training.checkpoint import attach, from_state, read_checkpoint, save_checkpoint
from training.dataloader import batches, order
from training.files import digest


def rate(cfg, step, total):
    warm = max(1, int(total * cfg.warmup_fraction))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm - 1)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2)


def optimizer_for(model, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": cfg.weight_decay},
              {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps)


def precision_for(device, requested):
    if requested == "auto":
        if device.type == "cpu":
            return "fp32"
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if requested != "fp32" and device.type != "cuda":
        raise ValueError("Use fp32 on CPU")
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU cannot run BF16. Use auto.")
    return requested


def turn_losses(losses, labels, eos):
    """One mean per complete reply. Prevent long answers from swamping short ones."""
    valid = labels != -100
    ends = (labels == eos).long().flatten()
    groups = (ends.cumsum(0) - ends)[valid.flatten()]
    values = losses[valid]
    totals = values.new_zeros(int(ends.sum())).scatter_add_(0, groups, values)
    sizes = torch.bincount(groups, minlength=len(totals))
    return totals / sizes, sizes


class Trainer:
    def __init__(self, cfg, tok, data, stage, out, device, *, model_config=None,
                 init=None, resume=False, interval=500, val_samples=256, log_interval=20):
        self.cfg, self.tok, self.stage = cfg, tok, stage
        self.train, self.val, data_hash = data
        self.out, self.device = Path(out), device
        self.interval, self.log_interval = interval, log_interval
        self.last = self.out / "last.pt"
        if min(cfg.batch_size, cfg.micro_batch_size, cfg.epochs, interval, val_samples, log_interval) < 1:
            raise ValueError("Batch sizes, epochs and intervals must be positive")
        if not self.train or not self.val:
            raise ValueError("Both splits are required")
        if not resume and self.out.exists() and any(self.out.iterdir()):
            raise FileExistsError("Run folder already in use. Pass --resume or choose a fresh --out.")
        if resume and init and stage != "lora":
            raise ValueError("Choose a new run with --init or an existing run with --resume")
        if stage != "pretrain" and not (init or resume):
            raise ValueError("Fine-tuning requires a pretrained checkpoint via --init")
        if stage == "lora" and not init:
            raise ValueError("LoRA always requires its original --init base, including resume")

        torch.manual_seed(cfg.seed)
        self.amp = precision_for(device, cfg.precision)
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[self.amp]
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp == "fp16")
        self.per_epoch = math.ceil(len(self.train) / cfg.batch_size)
        self.total = cfg.epochs * self.per_epoch
        self.validation_ids = order(len(self.val), cfg.seed, 100000)[:val_samples]
        self.settings = dict(train_config=asdict(cfg), data_sha256=data_hash, stage=stage,
                             total_steps=self.total, val_samples=val_samples)
        state = read_checkpoint(self.last, tok) if resume else None
        if state and any(state.get(k) != v for k, v in self.settings.items()):
            raise ValueError("Resume requires unchanged dataset, stage, schedule and training settings")
        self.adapter = None
        if state and stage != "lora":
            model = from_state(state, tok)
        elif init:
            model = from_state(read_checkpoint(init, tok), tok)
        else:
            if model_config is None or model_config.vocab_size < len(tok):
                raise ValueError("Provide a model configuration covering the tokenizer vocabulary")
            model = ModernTransformerLM(model_config)
        if stage == "lora":
            self.adapter = dict(rank=16, alpha=32, dropout=0.05, special_start=tok.pad,
                                targets=["qkv", "out_proj", "w1", "w2"])
            self.base_hash = digest(init)
            if state:
                self.adapter = state["lora_config"]
                model = attach(model, state, init)
            else:
                model = apply_lora(model, **self.adapter)
        self.model = model.to(device)
        self.opt = optimizer_for(self.model, cfg)
        self.step = self.tokens = 0
        self.best = float("inf")
        if state:
            self.opt.load_state_dict(state["optimizer"])
            self.step, self.tokens, self.best = state["step"], state["tokens_seen"], state["best"]
            if state["scaler"] and self.scaler.is_enabled():
                self.scaler.load_state_dict(state["scaler"])
            torch.set_rng_state(state["cpu_rng"])
            if device.type == "cuda" and state["gpu_rng"] is not None:
                torch.cuda.set_rng_state(state["gpu_rng"], device)
        self.out.mkdir(parents=True, exist_ok=True)
        print(f"{stage} | {device} {self.amp} | trainable "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} | "
              f"updates {self.step:,}/{self.total:,} | targets {self.tokens:,}", flush=True)

    def losses(self, x, y):
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.amp != "fp32"):
            logits = self.model(x.to(self.device))
            loss = F.cross_entropy(logits.flatten(0, 1), y.to(self.device).flatten(),
                                   ignore_index=-100, reduction="none")
        return loss.view_as(y)

    def update(self, indices):
        cfg = self.cfg
        micro = list(batches(self.train, indices, cfg.micro_batch_size, self.tok.pad))
        targets = sum(int((y != -100).sum()) for _, y in micro)
        turns = sum(int((y == self.tok.eos).sum()) for _, y in micro) if self.stage != "pretrain" else 0
        if not targets:
            raise ValueError("Batch has no supervised targets")
        lr = rate(cfg, self.step, self.total)
        for group in self.opt.param_groups:
            group["lr"] = lr
        for attempt in range(12):
            self.opt.zero_grad(set_to_none=True)
            value = torch.zeros((), device=self.device)
            for x, y in micro:
                losses = self.losses(x, y)
                if self.stage == "pretrain":
                    loss = losses.sum() / targets
                else:
                    means, _ = turn_losses(losses, y.to(self.device), self.tok.eos)
                    loss = means.sum() / turns
                value += loss.detach()
                self.scaler.scale(loss).backward()
            if not torch.isfinite(value):
                raise FloatingPointError(f"Non-finite loss at update {self.step}")
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip,
                                           error_if_nonfinite=not self.scaler.is_enabled())
            before = self.scaler.get_scale()
            self.scaler.step(self.opt)
            self.scaler.update()
            if self.scaler.get_scale() >= before:
                self.step += 1
                self.tokens += targets
                return value.item(), lr
            print(f"FP16 overflow. Retrying update {self.step} with reduced scale.")
        raise FloatingPointError("Repeated FP16 overflow. Try --precision fp32 in a new run.")

    @torch.inference_mode()
    def validate(self):
        self.model.eval()
        total = count = macro = short = nshort = examples = 0
        try:
            for x, y in batches(self.val, self.validation_ids, self.cfg.micro_batch_size, self.tok.pad):
                lengths = (y != -100).sum(dim=1)
                losses = self.losses(x, y).cpu()
                total += losses.sum().item()
                count += lengths.sum().item()
                if self.stage == "pretrain":
                    means = losses.sum(dim=1) / lengths
                else:
                    means, lengths = turn_losses(losses, y, self.tok.eos)
                examples += len(means)
                macro += means.sum().item()
                short += means[lengths <= 12].sum().item()
                nshort += int((lengths <= 12).sum())
        finally:
            self.model.train()
        if not math.isfinite(total):
            raise FloatingPointError("Non-finite validation loss")
        return dict(val_loss=total / count, example_loss=macro / examples,
                    short_loss=short / nshort if nshort else None, short_examples=nshort)

    def checkpoint(self, validate=True):
        metrics = self.validate() if validate else {}
        payload = dict(version=2, **self.settings, tokenizer=self.tok.fingerprint,
                       model_config=asdict(self.model.config), step=self.step,
                       tokens_seen=self.tokens, **metrics)
        if self.adapter:
            payload.update(lora_config=self.adapter, base_sha256=self.base_hash,
                           adapter_state_dict={k: v.detach() for k, v in self.model.named_parameters()
                                               if v.requires_grad})
        else:
            payload["model"] = self.model.state_dict()
        if validate:
            score = metrics["val_loss" if self.stage == "pretrain" else "example_loss"]
            if score < self.best:
                self.best = score
                save_checkpoint(self.out / "best.pt", payload)
        save_checkpoint(self.last, dict(payload, optimizer=self.opt.state_dict(),
                        scaler=self.scaler.state_dict(), best=self.best, cpu_rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None))
        if validate:
            self.log(dict(**metrics, best=self.best))

    def log(self, metrics):
        line = json.dumps(dict(step=self.step, total=self.total, targets=self.tokens, **metrics))
        print(line, flush=True)
        with (self.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def train_run(self, stop_after=None):
        self.model.train()
        end = min(self.total, self.step + stop_after) if stop_after else self.total
        if self.step == 0 and end:
            # Colab can disconnect before the first scheduled validation.
            self.checkpoint(validate=False)
        start, initial = time.monotonic(), self.tokens
        while self.step < end:
            epoch, cursor = divmod(self.step, self.per_epoch)
            perm = order(len(self.train), self.cfg.seed, epoch)
            for batch in range(cursor, self.per_epoch):
                begin = batch * self.cfg.batch_size
                loss, lr = self.update(perm[begin:begin+self.cfg.batch_size])
                if self.step == 1 or self.step % self.log_interval == 0:
                    self.log(dict(loss=loss, lr=lr, epoch=epoch+1,
                                  targets_per_sec=round((self.tokens-initial)/(time.monotonic()-start))))
                if self.step % self.interval == 0 or self.step % self.per_epoch == 0 or self.step == end:
                    self.checkpoint()
                if self.step >= end:
                    break
