"""Pinned byte-level BPE. Keep token IDs stable across Colab sessions."""
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer as BPE

REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SPECIAL = ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<USER>", "<BOT>")
CONTROL = ("<|endoftext|>",) + SPECIAL


class Tokenizer:
    def __init__(self, path=None):
        path = Path(path or hf_hub_download("gpt2", "tokenizer.json", revision=REVISION))
        self.bpe = BPE.from_file(str(path))
        self.bpe.add_special_tokens(list(SPECIAL))
        ids = [self.bpe.token_to_id(k) for k in CONTROL]
        if ids != list(range(50256, 50263)) or len(self) != 50263:
            raise ValueError("Unexpected GPT-2 vocabulary or special token order")
        self.eot, self.pad, self.unk, self.bos, self.eos, self.user, self.bot = ids
        self.fingerprint = hashlib.sha256(
            path.read_bytes() + repr(CONTROL).encode() + b"chat-v1"
        ).hexdigest()

    def __len__(self):
        return self.bpe.get_vocab_size()

    def encode(self, text):
        return self.bpe.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.bpe.decode(list(map(int, ids)), skip_special_tokens=True)

    @staticmethod
    def clean(text):
        if not isinstance(text, str) or not text.strip() or any(k in text for k in CONTROL):
            raise ValueError("Message is empty or contains a reserved token")
        return text.strip()

    def format_chat(self, user_text, bot_text=None, history=()):
        pieces = ["<BOS>"]
        for q, a in history:
            pieces.append(f"<USER> {self.clean(q)} <BOT> {self.clean(a)} <EOS>")
        pieces.append(f"<USER> {self.clean(user_text)} <BOT>")
        if bot_text is not None:
            pieces.append(f" {self.clean(bot_text)} <EOS>")
        return "".join(pieces)

    def dialogue(self, messages):
        """Unshifted tokens and assistant-only labels for complete turns."""
        if not messages or len(messages) % 2:
            raise ValueError("Expected complete user/assistant turns")
        ids, labels = [self.bos], [-100]
        for i, msg in enumerate(messages):
            assistant = i % 2 == 1
            if msg["role"] != ("assistant" if assistant else "user"):
                raise ValueError("Roles must alternate starting with user")
            content = self.clean(msg["content"])
            part = self.encode(f" {content} <EOS>" if assistant else f"<USER> {content} <BOT>")
            ids.extend(part)
            labels.extend(part if assistant else [-100] * len(part))
        return ids, labels
