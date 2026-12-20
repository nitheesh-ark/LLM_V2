"""Single-turn completion and multi-turn chat with checkpoint-specific architecture."""
import torch

from configs.inference_config import InferenceConfig
from tokenizer.tokenizer import Tokenizer
from training.checkpoint import attach, from_state, read_checkpoint


class InferenceEngine:
    def __init__(self, device=None, checkpoint=None, lora_checkpoint=None):
        if not checkpoint:
            raise ValueError("Specify a model checkpoint")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = Tokenizer()
        state = read_checkpoint(checkpoint, self.tokenizer)
        self.model = from_state(state, self.tokenizer)
        self.chat_default = bool(lora_checkpoint or state.get("stage") == "full"
                                 or ("validation_loss" in state and "epoch" in state))
        del state
        if lora_checkpoint:
            adapter = read_checkpoint(lora_checkpoint, self.tokenizer)
            self.model = attach(self.model, adapter, checkpoint)
        self.model.to(self.device).eval()
        self.history = []

    def reset(self):
        self.history.clear()

    def chat(self, message, **options):
        budget = options.get("max_new_tokens", InferenceConfig.max_new_tokens)
        while True:
            prompt = self.tokenizer.format_chat(message, history=self.history)
            if len(self.tokenizer.encode(prompt)) + budget <= self.model.config.context_len:
                break
            if not self.history:
                raise ValueError("Question plus answer budget exceeds context. Shorten one of them.")
            self.history.pop(0)
        reply = self.generate(prompt, **options)
        if reply:
            self.history.append((message.strip(), reply))
        return reply

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=InferenceConfig.max_new_tokens,
                 temperature=InferenceConfig.temperature, top_k=InferenceConfig.top_k,
                 repetition_penalty=InferenceConfig.repetition_penalty, top_p=InferenceConfig.top_p):
        if temperature < 0 or top_k < 0 or not 0 <= top_p <= 1 or repetition_penalty <= 0 or max_new_tokens < 1:
            raise ValueError("Invalid sampling options")
        tok = self.tokenizer
        ids = tok.encode(prompt)
        if not ids:
            raise ValueError("Empty prompt")
        start = len(ids)
        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-self.model.config.context_len:]], device=self.device)
            scores = self.model(x, last_only=True)[0, -1, :len(tok)].float()
            scores[[tok.pad, tok.bos, tok.unk]] = -torch.inf
            if repetition_penalty != 1 and len(ids) > start:
                recent = list(set(ids[max(start, len(ids)-64):]))
                vals = scores[recent]
                scores[recent] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
            if temperature == 0 or top_k == 1:
                i = int(scores.argmax())
            else:
                vals, indices = scores.topk(min(top_k or len(tok), len(tok)))
                probs = (vals / temperature).softmax(-1)
                if 0 < top_p < 1:
                    probs[probs.cumsum(0) - probs >= top_p] = 0
                i = int(indices[torch.multinomial(probs, 1)])
            if i in (tok.eos, tok.eot, tok.user, tok.bot):
                break
            ids.append(i)
        return tok.decode(ids[start:]).strip()


def interactive(engine, options):
    print("Use /reset to clear history, /exit to quit.")
    while True:
        try:
            question = input("You: ").strip()
            if question in {"/exit", "exit", "quit"}:
                return
            if question == "/reset":
                engine.reset()
            elif question:
                print("Assistant:", engine.chat(question, **options))
        except (EOFError, KeyboardInterrupt):
            return
        except ValueError as exc:
            print(exc)


if __name__ == "__main__":
    from main import main
    import sys
    main(["--mode", "infer", "--interactive", *sys.argv[1:]])
