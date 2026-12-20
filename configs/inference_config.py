from dataclasses import dataclass


@dataclass
class InferenceConfig:
    max_new_tokens: int = 128
    temperature: float = 0.65
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.08
