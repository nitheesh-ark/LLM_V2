import argparse
import torch

from configs.train_config import TrainConfig
from configs.model_config import ModelConfig
from configs.inference_config import InferenceConfig

from training.train import main as train_main
from testing.test import test
from model.transformers import ModernTransformerLM
from tokenizer.tokenizer import Tokenizer
from inference.interactive import InferenceEngine as Inference


def main():
    parser = argparse.ArgumentParser(description="LLM Control Panel")

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "test", "infer"],
    )

    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--prompt", type=str, default="Hello world")
    parser.add_argument("--chunk_id", type=int, default=None)

    args = parser.parse_args()

    # =========================
    # TRAIN
    # =========================
    if args.mode == "train":
        print("Entering TRAIN mode")

        if args.chunk_id is not None:
            TrainConfig.chunk_id = args.chunk_id
            print("Chunk ID set to:", TrainConfig.chunk_id)

        train_main()

    # =========================
    # TEST
    # =========================
    elif args.mode == "test":

        test(checkpoint=args.checkpoint)

    # =========================
    # INFER
    # =========================
    elif args.mode == "infer":

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ---- Tokenizer ----
        tokenizer = Tokenizer()

        # ---- Model Config ----
        model_config = ModelConfig()
        model_config.vocab_size = len(tokenizer)

        # ---- Model ----
        model = ModernTransformerLM(model_config)
        model.to(device)
        model.eval()

        # ---- Load Checkpoint (optional) ----
        if args.checkpoint is not None:
            state = torch.load(args.checkpoint, map_location=device)

            if "model" in state:
                model.load_state_dict(state["model"])
            else:
                model.load_state_dict(state)

            print("Checkpoint loaded.")

        else:
            print("No checkpoint provided. Using random weights.")

        # ---- Inference Engine ----
        infer_config = InferenceConfig()

        infer = Inference(
            model=model,
            tokenizer=tokenizer,
            config=infer_config,
        )

        output = infer.run(args.prompt)
        print("\nSystem :::", output)

if __name__ == "__main__":
    main()
