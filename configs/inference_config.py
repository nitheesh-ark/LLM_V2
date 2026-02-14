from dataclasses import dataclass


@dataclass
class InferenceConfig:
    # Generation length
    max_new_tokens: int = 150

    # Sampling
    temperature: float = 0.9
    top_k: int = 40
    top_p: float = 0.0        # 0 disables nucleus sampling

    # Repetition control
    repetition_penalty: float = 1.0

    # Stopping
    stop_on_eos: bool = True

    # Device override (optional)
    device: str | None = None
