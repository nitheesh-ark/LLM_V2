import torch
import torch.nn.functional as F
from pathlib import Path
import sys

from .checkpoint import save_checkpoint, load_checkpoint
from .logger import GlobalCSVLogger


class Trainer:
    def __init__(self, model, optimizer, config, ckpt_dir="checkpoints"):
        self.config = config

        # =========================================================
        # device
        # =========================================================
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = model.to(self.device)
        self.optimizer = optimizer

        # =========================================================
        # chunk id
        # =========================================================
        self.chunk_id = getattr(config, "chunk_id", 0)

        # =========================================================
        # checkpoint setup
        # =========================================================
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.ckpt_path = (
            self.ckpt_dir / f"ckpt_chunk_{self.chunk_id:03d}.pt"
        )

        # =========================================================
        # resume logic
        # =========================================================
        if self.ckpt_path.exists():
            ckpt = load_checkpoint(
                self.ckpt_path,
                self.model,
                self.optimizer,
                device=self.device,
            )
            self.step = ckpt["step"]
            self.tokens_seen = ckpt["tokens_seen"]

            print(
                f"🔁 Resumed | chunk={self.chunk_id:03d} "
                f"| step={self.step:,} "
                f"| tokens={self.tokens_seen:,}"
            )
        else:
            self.step = 0
            self.tokens_seen = 0
            print(
                f"🆕 Starting fresh | chunk={self.chunk_id:03d}"
            )

        # =========================================================
        # global logger
        # =========================================================
        self.logger = GlobalCSVLogger()

        print(
            f"🚀 Trainer ready | device={self.device} "
            f"| chunk={self.chunk_id:03d}"
        )

    # =============================================================
    # TRAIN
    # =============================================================
    def train(self, dataloader):
        self.model.train()

        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        print("\n📘 Training started\n")

        for inputs, targets in dataloader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            # -----------------------------------------------------
            # forward
            # -----------------------------------------------------
            with torch.amp.autocast(
                device_type=self.device.type,
                enabled=use_amp,
            ):
                logits = self.model(inputs)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.view(-1),
                    ignore_index=-100,
                )

            if not torch.isfinite(loss):
                self.optimizer.zero_grad(set_to_none=True)
                continue

            # -----------------------------------------------------
            # backward
            # -----------------------------------------------------
            scaler.scale(loss).backward()

            if (
                hasattr(self.config, "grad_clip")
                and self.config.grad_clip
                and self.config.grad_clip > 0
            ):
                scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.grad_clip,
                )

            scaler.step(self.optimizer)
            scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

            # -----------------------------------------------------
            # bookkeeping
            # -----------------------------------------------------
            batch_tokens = (targets != -100).sum().item()
            self.tokens_seen += batch_tokens
            self.step += 1

            current_lr = self.optimizer.param_groups[0]["lr"]

            # -----------------------------------------------------
            # CSV logging
            # -----------------------------------------------------
            self.logger.log(
                self.step,
                self.chunk_id,
                self.tokens_seen,
                loss.item(),
                current_lr,
            )

            # -----------------------------------------------------
            # clean console print
            # -----------------------------------------------------
            sys.stdout.write(
                f"\rstep={self.step:,} | "
                f"tokens={self.tokens_seen:,} | "
                f"loss={loss.item():.4f} | "
                f"lr={current_lr:.6f}"
            )
            sys.stdout.flush()

        # =========================================================
        # save checkpoint after chunk
        # =========================================================
        save_checkpoint(
            self.ckpt_path,
            self.model,
            self.optimizer,
            self.step,
            self.tokens_seen,
            self.chunk_id,
        )

        print("\n\n💾 Checkpoint saved")
        print("✅ Chunk training finished")
