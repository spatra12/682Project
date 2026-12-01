from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn


class DiscreteNoisyContextCorruptor(nn.Module):
    """
    Discrete Noisy Context Learning (NCL) corruption engine.

    Supports three token corruption strategies:
      - `uniform`: replaces masked positions with uniform random codebook IDs in [0, vocab_size).
      - `mask`: replaces masked positions with a dedicated [MASK] token ID (= vocab_size).
      - `nearest`: replaces masked positions with one of the top-K nearest codebook neighbors
        in latent space, simulating realistic autoregressive rollout confusions.

    Supports curriculum scheduling over epochs:
      - `constant`: fixed noise_level throughout training.
      - `linear_warmup`: linearly ramps from 0 -> noise_level over training.
      - `cosine_decay`: starts at noise_level and decays via cosine curve toward 0.
    """
    def __init__(
        self,
        vocab_size: int,
        strategy: str = "uniform",
        schedule: str = "constant",
        codebook_weights: Optional[torch.Tensor] = None,
        nearest_k: int = 8,
    ):
        super().__init__()
        if strategy not in {"uniform", "mask", "nearest"}:
            raise ValueError(f"Unknown NCL strategy: {strategy}")
        if schedule not in {"constant", "linear_warmup", "cosine_decay"}:
            raise ValueError(f"Unknown NCL schedule: {schedule}")

        self.vocab_size = vocab_size
        self.mask_token_id = vocab_size
        self.strategy = strategy
        self.schedule = schedule
        self.nearest_k = min(nearest_k, max(vocab_size - 1, 1))

        if strategy == "nearest":
            if codebook_weights is None:
                raise ValueError("`codebook_weights` is required when strategy='nearest'.")
            with torch.no_grad():
                # Pairwise L2 distances between codebook vectors
                dists = torch.cdist(codebook_weights.float(), codebook_weights.float(), p=2)
                # Exclude self (index 0) by setting diagonal to +inf
                dists.fill_diagonal_(float("inf"))
                neighbors = torch.topk(dists, k=self.nearest_k, dim=-1, largest=False).indices
            self.register_buffer("neighbors", neighbors)
        else:
            self.register_buffer("neighbors", None)

    def effective_noise_level(self, base_noise: float, epoch: int, total_epochs: int) -> float:
        """Compute scheduled noise probability for the given 1-indexed epoch."""
        if base_noise <= 0.0:
            return 0.0
        progress = min(max((epoch - 1) / max(total_epochs - 1, 1), 0.0), 1.0)
        if self.schedule == "constant":
            return base_noise
        if self.schedule == "linear_warmup":
            return base_noise * (0.2 + 0.8 * progress)
        if self.schedule == "cosine_decay":
            return base_noise * 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_noise

    def forward(
        self,
        tokens: torch.Tensor,
        noise_level: float,
        training: bool = True,
    ) -> torch.Tensor:
        if (not training) or noise_level <= 0.0:
            return tokens

        corrupt_mask = torch.rand_like(tokens.float()) < noise_level
        if not corrupt_mask.any():
            return tokens

        if self.strategy == "uniform":
            replacement = torch.randint_like(tokens, 0, self.vocab_size)
        elif self.strategy == "mask":
            replacement = torch.full_like(tokens, self.mask_token_id)
        elif self.strategy == "nearest":
            assert self.neighbors is not None
            rand_k = torch.randint(0, self.nearest_k, tokens.shape, device=tokens.device)
            replacement = self.neighbors[tokens.clamp(0, self.vocab_size - 1), rand_k]
        else:
            raise RuntimeError(f"Unhandled strategy: {self.strategy}")

        return torch.where(corrupt_mask, replacement, tokens)
