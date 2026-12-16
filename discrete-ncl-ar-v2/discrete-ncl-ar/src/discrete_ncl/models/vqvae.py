from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader


class ResidualBlock(nn.Module):
    """Lightweight 2D residual block for sharper VQ-VAE reconstructions."""
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(min(8, channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class FastDiscreteVQVAE(nn.Module):
    """
    Compact stride-8 discrete VQ-VAE (e.g., 128x128 -> 16x16 grid = 256 discrete tokens)
    with optional residual blocks and codebook perplexity/utilization telemetry.
    """
    def __init__(
        self,
        vocab_size: int = 256,
        latent_dim: int = 128,
        beta: float = 0.25,
        use_residual: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.beta = beta

        enc_layers = [
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, latent_dim, kernel_size=4, stride=2, padding=1),
        ]
        if use_residual:
            enc_layers.append(ResidualBlock(latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        self.codebook = nn.Embedding(vocab_size, latent_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / vocab_size, 1.0 / vocab_size)

        dec_layers = []
        if use_residual:
            dec_layers.append(ResidualBlock(latent_dim))
        dec_layers.extend([
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        ])
        self.decoder = nn.Sequential(*dec_layers)

    def quantize(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        b, d, h, w = z_e.shape
        flat = z_e.permute(0, 2, 3, 1).contiguous().view(-1, d)

        # Squared Euclidean distance ||z_e - e_k||^2
        dist = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * (flat @ self.codebook.weight.t())
            + self.codebook.weight.pow(2).sum(dim=1).unsqueeze(0)
        )
        indices = torch.argmin(dist, dim=1)
        z_q = self.codebook(indices).view(b, h, w, d).permute(0, 3, 1, 2).contiguous()

        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commit_loss = F.mse_loss(z_q.detach(), z_e)
        vq_loss = codebook_loss + self.beta * commit_loss

        # Straight-through estimator
        z_q_st = z_e + (z_q - z_e).detach()

        # Codebook utilization & perplexity diagnostics
        with torch.no_grad():
            counts = torch.bincount(indices, minlength=self.vocab_size).float()
            probs = counts / counts.sum().clamp_min(1.0)
            nonzero = probs[probs > 0]
            entropy = -(nonzero * nonzero.log()).sum()
            perplexity = float(torch.exp(entropy).item())
            utilization = float((counts > 0).float().mean().item())

        stats = {"codebook_perplexity": perplexity, "codebook_utilization": utilization}
        return z_q_st, vq_loss, indices.view(b, h * w), stats

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        z_e = self.encoder(x)
        z_q_st, vq_loss, indices, stats = self.quantize(z_e)
        recon = self.decoder(z_q_st)
        recon_loss = F.mse_loss(recon, x)
        total_loss = recon_loss + vq_loss
        stats["recon_loss"] = float(recon_loss.item())
        stats["vq_loss"] = float(vq_loss.item())
        return recon, total_loss, indices, stats

    @torch.no_grad()
    def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        z_e = self.encoder(x)
        _, _, indices, _ = self.quantize(z_e)
        return indices

    @torch.no_grad()
    def decode_tokens(self, indices: torch.Tensor, grid_size: int = 16) -> torch.Tensor:
        b = indices.size(0)
        z_q = self.codebook(indices.clamp(0, self.vocab_size - 1))
        z_q = z_q.view(b, grid_size, grid_size, self.latent_dim).permute(0, 3, 1, 2).contiguous()
        return self.decoder(z_q)


class DiscreteTokenizerWrapper(nn.Module):
    """
    Unified discrete image tokenizer supporting pretrained Hugging Face `diffusers.VQModel`
    with an automatic, fast-converging `FastDiscreteVQVAE` fallback.
    """
    def __init__(
        self,
        device: torch.device,
        img_size: int = 128,
        grid_size: int = 16,
        vocab_size: int = 256,
        latent_dim: int = 128,
        beta: float = 0.25,
        use_residual: bool = True,
        try_pretrained: bool = False,
        pretrained_repo: str = "CompVis/ldm-vqgan-f8",
    ):
        super().__init__()
        self.device = device
        self.img_size = img_size
        self.grid_size = grid_size
        self.use_hf_vq = False
        self.hf_vq = None
        self.local_vq: Optional[FastDiscreteVQVAE] = None
        self.vocab_size = vocab_size
        self.tokenizer_name = f"FastDiscreteVQVAE(vocab={vocab_size})"

        if try_pretrained:
            try:
                from diffusers import VQModel
                vq = VQModel.from_pretrained(pretrained_repo).to(device).eval()
                if hasattr(vq, "quantize") and hasattr(vq.quantize, "embedding") and hasattr(vq.quantize, "n_e"):
                    for p in vq.parameters():
                        p.requires_grad = False
                    self.hf_vq = vq
                    self.vocab_size = int(vq.quantize.n_e)
                    self.use_hf_vq = True
                    self.tokenizer_name = f"{pretrained_repo}(vocab={self.vocab_size})"
            except Exception as e:
                print(f"[Tokenizer] Pretrained load failed ({e}); falling back to FastDiscreteVQVAE.")

        if not self.use_hf_vq:
            self.local_vq = FastDiscreteVQVAE(
                vocab_size=vocab_size,
                latent_dim=latent_dim,
                beta=beta,
                use_residual=use_residual,
            ).to(device)

    def get_codebook_weights(self) -> torch.Tensor:
        """Return codebook embedding table (vocab_size, latent_dim) for semantic NCL corruption."""
        if self.use_hf_vq:
            return self.hf_vq.quantize.embedding.weight.detach()
        assert self.local_vq is not None
        return self.local_vq.codebook.weight.detach()

    def fit(
        self,
        train_loader: DataLoader,
        epochs: int = 6,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> list[dict]:
        """Train the local FastDiscreteVQVAE if no pretrained VQ model was loaded."""
        if self.use_hf_vq or self.local_vq is None:
            return []

        opt = optim.AdamW(self.local_vq.parameters(), lr=lr, weight_decay=weight_decay)
        history = []
        for ep in range(1, epochs + 1):
            self.local_vq.train()
            tot_loss, tot_ppl, tot_util = 0.0, 0.0, 0.0
            for imgs, _ in train_loader:
                imgs = imgs.to(self.device)
                opt.zero_grad(set_to_none=True)
                _, loss, _, stats = self.local_vq(imgs)
                loss.backward()
                opt.step()
                tot_loss += float(loss.item())
                tot_ppl += stats["codebook_perplexity"]
                tot_util += stats["codebook_utilization"]

            n = max(len(train_loader), 1)
            rec = {
                "epoch": ep,
                "loss": tot_loss / n,
                "codebook_perplexity": tot_ppl / n,
                "codebook_utilization": tot_util / n,
            }
            history.append(rec)
            print(
                f"  [VQVAE] Epoch {ep:02d}/{epochs:02d} | Loss: {rec['loss']:.4f} | "
                f"Codebook PPL: {rec['codebook_perplexity']:.1f} | Util: {rec['codebook_utilization']*100:.1f}%"
            )
        self.local_vq.eval()
        return history

    @torch.no_grad()
    def encode_to_tokens(self, imgs: torch.Tensor) -> torch.Tensor:
        imgs = imgs.to(self.device)
        if self.use_hf_vq:
            enc = self.hf_vq.encode(imgs).latents
            if enc.shape[-1] != self.grid_size:
                enc = F.interpolate(enc, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
            _, _, (_, _, indices) = self.hf_vq.quantize(enc)
            return indices.view(imgs.size(0), -1).long()
        assert self.local_vq is not None
        return self.local_vq.encode_tokens(imgs).long()

    @torch.no_grad()
    def decode_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.to(self.device).clamp(0, self.vocab_size - 1)
        if self.use_hf_vq:
            b = tokens.size(0)
            emb = self.hf_vq.quantize.embedding(tokens)
            d = emb.shape[-1]
            latents = emb.view(b, self.grid_size, self.grid_size, d).permute(0, 3, 1, 2).contiguous()
            if hasattr(self.hf_vq, "post_quant_conv") and self.hf_vq.post_quant_conv is not None:
                latents = self.hf_vq.post_quant_conv(latents)
            dec = self.hf_vq.decode(latents).sample
            dec = F.interpolate(dec, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            return ((dec.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
        assert self.local_vq is not None
        recon = self.local_vq.decode_tokens(tokens, grid_size=self.grid_size)
        return ((recon.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
