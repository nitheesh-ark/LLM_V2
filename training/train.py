import torch
from configs.train_config import TrainConfig
from configs.model_config import ModelConfig
from model.transformers import ModernTransformerLM as Model
from .dataloader import build_dataloader
from training.training import Trainer

def main():
    # 🔹 load config
    config = TrainConfig()

    # 🔹 device safe
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 🔹 model with ModelConfig
    model_config = ModelConfig()
    model = Model(model_config).to(device)

    # 🔹 optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    # 🔹 dataloader
    dataloader = build_dataloader(
        token_folder=config.token_folder,
        chunk_id=config.chunk_id,       # uses chunk_id from TrainConfig
        seq_len=config.context_length,
        batch_size=config.batch_size,
    )

    # 🔹 trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        config=config,
        ckpt_dir=config.ckpt_dir,
    )

    # 🔹 start training
    trainer.train(dataloader)


if __name__ == "__main__":
    main()
