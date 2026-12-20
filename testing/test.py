import torch


@torch.inference_mode()
def check(engine):
    ids = engine.tokenizer.encode("A short question about rainfall.")
    x = torch.tensor([ids], device=engine.device)
    full = engine.model(x)
    prefix = engine.model(x[:, :-1])
    if not torch.isfinite(full).all():
        raise ValueError("Non-finite model predictions")
    torch.testing.assert_close(full[:, :-1], prefix, atol=2e-4, rtol=1e-4)
    print("Finite logits and causal prefix check passed", tuple(full.shape))
