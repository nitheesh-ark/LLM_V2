import csv
from pathlib import Path


class GlobalCSVLogger:
    def __init__(self, log_dir="logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.log_file = self.log_dir / "training_log.csv"

        if not self.log_file.exists():
            with open(self.log_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["step", "chunk_id", "tokens_seen", "loss", "lr"]
                )

    def log(self, step, chunk_id, tokens_seen, loss, lr):
        with open(self.log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [step, chunk_id, tokens_seen, loss, lr]
            )
