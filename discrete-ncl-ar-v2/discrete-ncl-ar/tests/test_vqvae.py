import torch

from discrete_ncl.models import FastDiscreteVQVAE, DiscreteTokenizerWrapper


def test_vqvae_forward_shapes_and_gradients():
    model = FastDiscreteVQVAE(vocab_size=32, latent_dim=16, use_residual=True)
    x = torch.randn(4, 3, 32, 32, requires_grad=True)
    recon, loss, indices, stats = model(x)

    assert recon.shape == x.shape
    assert indices.shape == (4, 16)  # (32/8)^2 = 16 tokens
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert 0.0 < stats["codebook_utilization"] <= 1.0
    assert stats["codebook_perplexity"] >= 1.0

    # Verify straight-through gradient reaches encoder & input
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert model.codebook.weight.grad is not None


def test_tokenizer_encode_decode_roundtrip(cpu_device):
    tok = DiscreteTokenizerWrapper(
        device=cpu_device,
        img_size=32,
        grid_size=4,
        vocab_size=24,
        latent_dim=16,
        try_pretrained=False,
    )
    imgs = torch.rand(3, 3, 32, 32) * 2.0 - 1.0
    indices = tok.encode_to_tokens(imgs)
    assert indices.shape == (3, 16)
    assert indices.dtype == torch.long
    assert indices.min().item() >= 0 and indices.max().item() < 24

    decoded = tok.decode_from_tokens(indices)
    assert decoded.shape == (3, 3, 32, 32)
    assert decoded.min().item() >= 0.0 and decoded.max().item() <= 1.0
