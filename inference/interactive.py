import torch
import torch.nn.functional as F

from tokenizer.tokenizer import Tokenizer
from model.transformers import ModernTransformerLM as Model
from configs.model_config import ModelConfig


class InferenceEngine:
    def __init__(self, device: str = None, checkpoint: str = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # ---- Tokenizer ----
        self.tokenizer = Tokenizer()

        # ---- Model ----
        model_config = ModelConfig()
        model_config.vocab_size = len(self.tokenizer)

        self.model = Model(model_config)
        self.model.to(self.device)
        self.model.eval()

        # ---- Load checkpoint (optional) ----
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location=self.device)

            if "model" in state:
                self.model.load_state_dict(state["model"])
            else:
                self.model.load_state_dict(state)

            print("Checkpoint loaded.")
        else:
            print("No checkpoint provided. Using random weights.")

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
    ):
        input_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor(
            input_ids,
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(0)

        for _ in range(max_new_tokens):
            logits = self.model(input_ids)
            next_token_logits = logits[:, -1, :] / temperature

            if top_k > 0:
                values, indices = torch.topk(next_token_logits, top_k)
                probs = torch.zeros_like(next_token_logits)
                probs.scatter_(1, indices, F.softmax(values, dim=-1))
            else:
                probs = F.softmax(next_token_logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)

            if next_token.item() == self.tokenizer.eos_token_id:
                break

        return self.tokenizer.decode(input_ids[0].tolist())


if __name__ == "__main__":
    engine = InferenceEngine()

    while True:
        user_input = input("\nYou: ")

        prompt = engine.tokenizer.format_chat(user_input)

        output = engine.generate(
            prompt,
            max_new_tokens=50,
            temperature=0.9,
            top_k=40,
        )

        print("\nBot:", output)
