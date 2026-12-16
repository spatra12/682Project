import torch

from discrete_ncl.models import DiscreteCausalAR, DiscreteNoisyContextCorruptor


def test_causal_mask_prevents_future_leakage():
    """Modifying tokens at t >= k must not change logits at positions < k."""
    torch.manual_seed(0)
    model = DiscreteCausalAR(vocab_size=32, embed_dim=32, num_heads=4, num_layers=2, max_seq_len=16, dropout=0.0)
    model.eval()

    x1 = torch.randint(0, 32, (2, 12))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 1) % 32  # Perturb future positions

    logits1 = model(x1, noise_level=0.0)
    logits2 = model(x2, noise_level=0.0)

    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-5)
    assert not torch.allclose(logits1[:, 6:, :], logits2[:, 6:, :], atol=1e-4)


def test_rollout_generation_shapes_and_mask_ncl():
    corruptor = DiscreteNoisyContextCorruptor(vocab_size=20, strategy="mask")
    model = DiscreteCausalAR(
        vocab_size=20,
        embed_dim=32,
        num_heads=4,
        num_layers=2,
        max_seq_len=16,
        use_mask_token=True,
        corruptor=corruptor,
    )
    # Training pass with mask corruption
    model.train()
    inp = torch.randint(0, 20, (2, 15))
    logits = model(inp, noise_level=0.3)
    assert logits.shape == (2, 15, 20)

    # Rollout generation with top-k & top-p
    prompt = torch.randint(0, 20, (2, 4))
    seq, step_logits = model.generate_rollout(prompt, target_len=16, temperature=0.8, top_k=5, top_p=0.9)
    assert seq.shape == (2, 16)
    assert step_logits.shape == (2, 12, 20)
    assert torch.equal(seq[:, :4], prompt)
