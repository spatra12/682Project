from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from discrete_ncl.config import ExperimentConfig
from discrete_ncl.models import DiscreteCausalAR, DiscreteNoisyContextCorruptor


class ARTrainer:
    """
    Production trainer for DiscreteCausalAR with:
      - Mixed precision (AMP) on CUDA
      - Linear warmup + cosine learning rate decay
      - Gradient norm clipping
      - Scheduled Discrete NCL context corruption
      - Optional checkpointing
    """
    def __init__(
        self,
        cfg: ExperimentConfig,
        vocab_size: int,
        device: torch.device,
        use_cuda: bool,
        amp_dtype: torch.dtype,
        codebook_weights: Optional[torch.Tensor] = None,
    ):
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.device = device
        self.use_cuda = use_cuda
        self.amp_dtype = amp_dtype
        self.codebook_weights = codebook_weights
        self.criterion = nn.CrossEntropyLoss()

    def build_model(self, strategy: str, schedule: str) -> Tuple[DiscreteCausalAR, DiscreteNoisyContextCorruptor]:
        corruptor = DiscreteNoisyContextCorruptor(
            vocab_size=self.vocab_size,
            strategy=strategy,
            schedule=schedule,
            codebook_weights=self.codebook_weights,
        ).to(self.device)

        model = DiscreteCausalAR(
            vocab_size=self.vocab_size,
            embed_dim=self.cfg.model.embed_dim,
            num_heads=self.cfg.model.num_heads,
            num_layers=self.cfg.model.num_layers,
            max_seq_len=self.cfg.data.seq_len,
            ffn_mult=self.cfg.model.ffn_mult,
            dropout=self.cfg.model.dropout,
            use_mask_token=(strategy == "mask"),
            tie_weights=self.cfg.model.tie_weights,
            corruptor=corruptor,
        ).to(self.device)
        return model, corruptor

    @torch.no_grad()
    def eval_teacher_forced_loss(self, model: DiscreteCausalAR, loader: DataLoader) -> float:
        model.eval()
        losses = []
        for (toks,) in loader:
            toks = toks.to(self.device)
            inp, tgt = toks[:, :-1], toks[:, 1:]
            with torch.amp.autocast("cuda", enabled=self.use_cuda, dtype=self.amp_dtype):
                logits = model(inp, noise_level=0.0)
                loss = self.criterion(logits.reshape(-1, self.vocab_size), tgt.reshape(-1))
            losses.append(float(loss.item()))
        return float(np.mean(losses))

    def _compute_lr(self, epoch: int, total_epochs: int) -> float:
        warmup = max(self.cfg.training.warmup_epochs, 0)
        base_lr = self.cfg.training.lr
        min_lr = self.cfg.training.min_lr
        if warmup > 0 and epoch <= warmup:
            return base_lr * (epoch / warmup)
        progress = (epoch - warmup) / max(total_epochs - warmup, 1)
        progress = min(max(progress, 0.0), 1.0)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    def fit(
        self,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        noise_level: float,
        strategy: Optional[str] = None,
        schedule: Optional[str] = None,
        epochs: Optional[int] = None,
        label: str = "AR",
        checkpoint_dir: Optional[str | Path] = None,
    ) -> Tuple[DiscreteCausalAR, List[Dict[str, float]]]:
        strategy = strategy or self.cfg.ncl.strategy
        schedule = schedule or self.cfg.ncl.schedule
        epochs = epochs or self.cfg.training.epochs

        torch.manual_seed(self.cfg.seed)
        model, corruptor = self.build_model(strategy=strategy, schedule=schedule)
        opt = optim.AdamW(
            model.parameters(),
            lr=self.cfg.training.lr,
            weight_decay=self.cfg.training.weight_decay,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(self.use_cuda and self.amp_dtype == torch.float16))

        best_val = float("inf")
        history: List[Dict[str, float]] = []
        if checkpoint_dir is not None:
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

        for ep in range(1, epochs + 1):
            cur_lr = self._compute_lr(ep, epochs)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            eff_noise = corruptor.effective_noise_level(noise_level, ep, epochs)
            model.train()
            tr_losses = []

            for (toks,) in train_loader:
                toks = toks.to(self.device)
                inp, tgt = toks[:, :-1], toks[:, 1:]
                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=self.use_cuda, dtype=self.amp_dtype):
                    logits = model(inp, noise_level=eff_noise)
                    loss = self.criterion(logits.reshape(-1, self.vocab_size), tgt.reshape(-1))

                scaler.scale(loss).backward()
                if self.cfg.training.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.training.grad_clip)
                scaler.step(opt)
                scaler.update()
                tr_losses.append(float(loss.item()))

            tr_loss = float(np.mean(tr_losses))
            val_loss = self.eval_teacher_forced_loss(model, eval_loader)
            history.append({
                "epoch": ep,
                "lr": cur_lr,
                "effective_noise": eff_noise,
                "train_loss": tr_loss,
                "val_loss": val_loss,
            })
            print(
                f"  [{label}] Epoch {ep:02d}/{epochs:02d} | LR: {cur_lr:.2e} | "
                f"Noise: {eff_noise:.3f} | Train: {tr_loss:.4f} | Val: {val_loss:.4f}"
            )

            if checkpoint_dir is not None and val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), str(Path(checkpoint_dir) / f"{label}_best.pt"))

        return model, history
