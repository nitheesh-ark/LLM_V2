import torch

from configs.model_config import ModelConfig
from model.transformers import ModernTransformerLM
from tokenizer.tokenizer import Tokenizer


def test(checkpoint=None):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Tokenizer
    tokenizer = Tokenizer()

    # Model
    config = ModelConfig()
    config.vocab_size = len(tokenizer)

    model = ModernTransformerLM(config).to(device)

    # Load checkpoint if provided
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location=device)

        if "model" in state:
            model.load_state_dict(state["model"])
        else:
            model.load_state_dict(state)

        print("Checkpoint loaded.")

    model.eval()

    # Simple forward test
    sample_text = "Hello world"
    input_ids = tokenizer.encode(sample_text)
    input_ids = torch.tensor(input_ids, device=device).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_ids)

    print("Test successful.")
    print("Logits shape:", logits.shape)
