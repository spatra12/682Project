from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .corruption import DiscreteNoisyContextCorruptor


class DiscreteCausalAR(nn.Module):
    """
    Pre-Norm Causal Autoregressive Transformer for discrete visual token grids.
    Supports integrated Discrete NCL corruption, weight tying, and Top-k / Top-p
    (nucleus) autoregressive rollout generation.
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        max_seq_len: int = 256,
        ffn_mult: int = 4,
        dropout: float = 0.1,
        use_mask_token: bool = False,
        tie_weights: bool = False,
        corruptor: Optional[DiscreteNoisyContextCorruptor] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.use_mask_token = use_mask_token
        self.corruptor = corruptor

        # Reserve an extra embedding row if [MASK] token corruption is enabled
        num_embeddings = vocab_size + 1 if use_mask_token else vocab_size
        self.tok_emb = nn.Embedding(num_embeddings, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        self.emb_drop = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * ffn_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

        if tie_weights and not use_mask_token:
            self.head.weight = self.tok_emb.weight

    def _corrupt_inputs(self, ctx_tokens: torch.Tensor, noise_level: float) -> torch.Tensor:
        if not self.training or noise_level <= 0.0:
            return ctx_tokens
        if self.corruptor is not None:
            return self.corruptor(ctx_tokens, noise_level=noise_level, training=True)
        # Default fallback: uniform random token swap
        corrupt_mask = torch.rand_like(ctx_tokens.float()) < noise_level
        rand_toks = torch.randint_like(ctx_tokens, 0, self.vocab_size)
        return torch.where(corrupt_mask, rand_toks, ctx_tokens)

    def forward(self, ctx_tokens: torch.Tensor, noise_level: float = 0.0) -> torch.Tensor:
        b, t = ctx_tokens.shape
        if t > self.max_seq_len:
            raise ValueError(f"Sequence length {t} exceeds max_seq_len {self.max_seq_len}.")

        x_in = self._corrupt_inputs(ctx_tokens, noise_level)
        h = self.emb_drop(self.tok_emb(x_in) + self.pos_emb[:, :t, :])
        causal_mask = nn.Transformer.generate_square_subsequent_mask(t, device=x_in.device)
        h = self.blocks(h, mask=causal_mask, is_causal=True)
        h = self.norm_f(h)
        return self.head(h)

    @staticmethod
    def _filter_logits(
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        scaled = logits / max(temperature, 1e-5)

        if top_k is not None and top_k > 0:
            k = min(top_k, scaled.size(-1))
            thresh = torch.topk(scaled, k, dim=-1).values[:, [-1]]
            scaled = torch.where(scaled < thresh, torch.full_like(scaled, float("-inf")), scaled)

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_remove = cum_probs > top_p
            # Keep at least the highest-probability token
            sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
            sorted_remove[:, 0] = False
            remove_mask = torch.zeros_like(scaled, dtype=torch.bool).scatter_(1, sorted_indices, sorted_remove)
            scaled = scaled.masked_fill(remove_mask, float("-inf"))

        return scaled

    @torch.no_grad()
    def generate_rollout(
        self,
        prompt_tokens: torch.Tensor,
        target_len: Optional[int] = None,
        temperature: float = 0.85,
        top_k: Optional[int] = 25,
        top_p: Optional[float] = 0.95,
        greedy: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Autoregressive rollout starting from `prompt_tokens` (B, P) up to `target_len`.
        Returns (generated_sequence, step_logits).
        """
        self.eval()
        target_len = target_len or self.max_seq_len
        seq = prompt_tokens.clone()
        step_logits = []

        while seq.size(1) < target_len:
            cur_ctx = seq[:, -self.max_seq_len:]
            logits = self.forward(cur_ctx, noise_level=0.0)[:, -1, :]
            step_logits.append(logits.unsqueeze(1))

            if greedy:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                filtered = self._filter_logits(logits, temperature=temperature, top_k=top_k, top_p=top_p)
                probs = F.softmax(filtered, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

            seq = torch.cat([seq, next_tok], dim=1)

        logits_hist = torch.cat(step_logits, dim=1) if step_logits else None
        return seq, logits_hist
