import torch
import pytest

from discrete_ncl.models import DiscreteNoisyContextCorruptor


@pytest.mark.parametrize("strategy", ["uniform", "mask", "nearest"])
def test_corruptor_eval_mode_is_identity(strategy):
    codebook = torch.randn(16, 8) if strategy == "nearest" else None
    corruptor = DiscreteNoisyContextCorruptor(vocab_size=16, strategy=strategy, codebook_weights=codebook)
    toks = torch.randint(0, 16, (4, 32))
    out = corruptor(toks, noise_level=0.5, training=False)
    assert torch.equal(out, toks)


def test_mask_strategy_uses_mask_token_id():
    corruptor = DiscreteNoisyContextCorruptor(vocab_size=16, strategy="mask")
    toks = torch.zeros(4, 32, dtype=torch.long)
    out = corruptor(toks, noise_level=1.0, training=True)
    assert torch.all(out == 16)


def test_nearest_strategy_never_replaces_with_self():
    torch.manual_seed(0)
    codebook = torch.eye(16)
    corruptor = DiscreteNoisyContextCorruptor(vocab_size=16, strategy="nearest", codebook_weights=codebook, nearest_k=4)
    toks = torch.randint(0, 16, (8, 32))
    out = corruptor(toks, noise_level=1.0, training=True)
    assert not torch.any(out == toks)


def test_noise_schedules():
    c_warm = DiscreteNoisyContextCorruptor(vocab_size=16, schedule="linear_warmup")
    c_cos = DiscreteNoisyContextCorruptor(vocab_size=16, schedule="cosine_decay")
    assert c_warm.effective_noise_level(0.2, 1, 5) < c_warm.effective_noise_level(0.2, 5, 5)
    assert c_cos.effective_noise_level(0.2, 1, 5) > c_cos.effective_noise_level(0.2, 5, 5)
