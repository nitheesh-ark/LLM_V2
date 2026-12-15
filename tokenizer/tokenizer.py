from transformers import AutoTokenizer


class Tokenizer:
    def __init__(
        self,
        model_name: str = "gpt2",
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True
        )

        # -------------------------------------------------
        # Add special tokens for chat / finetuning
        # -------------------------------------------------
        special_tokens = {
            "pad_token": "<PAD>",
            "unk_token": "<UNK>",
            "bos_token": "<BOS>",
            "eos_token": "<EOS>",
            "additional_special_tokens": [
                "<USER>",
                "<BOT>",
            ],
        }

        self.tokenizer.add_special_tokens(special_tokens)

        # Make sure padding side is correct for causal LM
        self.tokenizer.padding_side = "right"

    # -------------------------------------------------
    # Encode
    # -------------------------------------------------
    def encode(self, text: str) -> list[int]:
        return self.tokenizer(
            text,
            add_special_tokens=False
        )["input_ids"]

    # -------------------------------------------------
    # Encode with special tokens
    # -------------------------------------------------
    def encode_with_special_tokens(self, text: str) -> list[int]:
        return self.tokenizer(
            text,
            add_special_tokens=True
        )["input_ids"]

    # -------------------------------------------------
    # Decode
    # -------------------------------------------------
    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True
        )

    # -------------------------------------------------
    # Chat template helper
    # -------------------------------------------------
    def format_chat(self, user_text: str, bot_text: str | None = None) -> str:
        if bot_text is None:
            return f"<BOS><USER> {user_text} <BOT>"
        return f"<BOS><USER> {user_text} <BOT> {bot_text} <EOS>"

    # -------------------------------------------------
    # Save tokenizer
    # -------------------------------------------------
    def save(self, path: str):
        self.tokenizer.save_pretrained(path)

    # -------------------------------------------------
    # Length
    # -------------------------------------------------
    def __len__(self) -> int:
        return len(self.tokenizer)


# -------------------------------------------------
# Test
# -------------------------------------------------
if __name__ == "__main__":
    tokenizer = Tokenizer()

    print("Vocab size:", len(tokenizer))

    text = "<PAD>"
    print("text: ",text)
    ids = tokenizer.encode(text)

    print("Token IDs:", ids)
    print("Decoded :", tokenizer.decode(ids))

    chat = tokenizer.format_chat("How are you?")
    print("Chat formatted:", chat)
