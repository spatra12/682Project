"""
vqvae.py
--------
A small VQ-VAE image tokenizer.

Why do we need it?
  Autoregressive (AR) models cannot model raw pixels efficiently. We first compress every image
  into a small grid of codes (e.g. 16x16). Each grid position holds
     * a DISCRETE token  (index into a codebook)       -> used by the next-token AR baseline
     * a CONTINUOUS vector (the codebook embedding)    -> used by the Next-X (xAR-style) model
  Both model families therefore see exactly the same information, which keeps the comparison fair.

Codebook learning uses exponential-moving-average (EMA) updates and dead-code restarts,
which is much more stable than the plain VQ-VAE loss.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.n2 = nn.GroupNorm(32, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Encoder(nn.Module):
    """Image (B,3,H,W) -> continuous latents (B,D,H/f,W/f)."""

    def __init__(self, base_ch, embed_dim, n_down):
        super().__init__()
        layers = [nn.Conv2d(3, base_ch, 3, 1, 1)]
        c = base_ch
        for i in range(n_down):
            c_out = base_ch * min(2 ** i, 4)
            layers += [ResBlock(c, c_out), nn.Conv2d(c_out, c_out, 3, 2, 1)]  # stride-2 = downsample
            c = c_out
        layers += [ResBlock(c, c), ResBlock(c, c), nn.GroupNorm(32, c), nn.SiLU(),
                   nn.Conv2d(c, embed_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """Quantized latents (B,D,h,w) -> image (B,3,H,W)."""

    def __init__(self, base_ch, embed_dim, n_down):
        super().__init__()
        c = base_ch * min(2 ** (n_down - 1), 4)
        layers = [nn.Conv2d(embed_dim, c, 3, 1, 1), ResBlock(c, c), ResBlock(c, c)]
        for i in reversed(range(n_down)):
            c_out = base_ch * min(2 ** max(i - 1, 0), 4)
            layers += [ResBlock(c, c_out), nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(c_out, c_out, 3, 1, 1)]
            c = c_out
        layers += [nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class VectorQuantizerEMA(nn.Module):
    """Codebook with EMA updates + restart of unused ("dead") codes."""

    def __init__(self, num_codes, dim, decay=0.99, eps=1e-5, beta=0.25, dead_threshold=0.1):
        super().__init__()
        self.K, self.D, self.decay, self.eps, self.beta = num_codes, dim, decay, eps, beta
        self.dead_threshold = dead_threshold
        self.register_buffer("embed", torch.randn(num_codes, dim) * 0.1)
        self.register_buffer("cluster_size", torch.ones(num_codes))
        self.register_buffer("embed_avg", self.embed.clone())
        self.register_buffer("initted", torch.zeros(1))

    @torch.no_grad()
    def nearest(self, flat):
        """flat: (n, D) float32 -> index of closest codebook vector (n,)"""
        dist = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t()
                + self.embed.pow(2).sum(1)[None])
        return dist.argmin(1)

    def forward(self, z):
        # z: (B, D, H, W). Quantization is always done in float32.
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = z.float()
            B, D, H, W = z.shape
            flat = z.permute(0, 2, 3, 1).reshape(-1, D)

            if self.training and self.initted.item() == 0:
                # initialise the codebook from random encoder outputs
                sel = flat[torch.randint(0, flat.size(0), (self.K,), device=flat.device)]
                self.embed.copy_(sel)
                self.embed_avg.copy_(sel)
                self.cluster_size.fill_(1.0)
                self.initted.fill_(1)

            idx = self.nearest(flat.detach())

            if self.training:
                with torch.no_grad():
                    counts = torch.bincount(idx, minlength=self.K).float()
                    sums = torch.zeros(self.K, D, device=flat.device).index_add_(0, idx, flat.detach())
                    self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
                    self.embed_avg.mul_(self.decay).add_(sums, alpha=1 - self.decay)
                    n = self.cluster_size.sum()
                    size = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
                    self.embed.copy_(self.embed_avg / size.unsqueeze(1))
                    # restart dead codes with random encoder outputs
                    dead = self.cluster_size < self.dead_threshold
                    if dead.any():
                        n_dead = int(dead.sum())
                        sel = flat[torch.randint(0, flat.size(0), (n_dead,), device=flat.device)]
                        self.embed[dead] = sel
                        self.embed_avg[dead] = sel
                        self.cluster_size[dead] = 1.0

            zq = self.embed[idx].view(B, H, W, D).permute(0, 3, 1, 2)
            commit = self.beta * F.mse_loss(z, zq.detach())
            zq_st = z + (zq - z).detach()  # straight-through estimator

            probs = torch.bincount(idx, minlength=self.K).float() / idx.numel()
            perplexity = torch.exp(-(probs * torch.log(probs + 1e-10)).sum())
            return zq_st, commit, idx.view(B, H, W), perplexity


class VQVAE(nn.Module):
    def __init__(self, image_size=128, downsample=8, codebook_size=1024, embed_dim=32, base_ch=64):
        super().__init__()
        assert downsample & (downsample - 1) == 0, "downsample must be a power of two"
        self.cfg = dict(image_size=image_size, downsample=downsample, codebook_size=codebook_size,
                        embed_dim=embed_dim, base_ch=base_ch)
        n_down = int(math.log2(downsample))
        self.grid = image_size // downsample
        self.embed_dim = embed_dim
        self.codebook_size = codebook_size
        self.encoder = Encoder(base_ch, embed_dim, n_down)
        self.quant = VectorQuantizerEMA(codebook_size, embed_dim)
        self.decoder = Decoder(base_ch, embed_dim, n_down)

    def forward(self, x):
        z = self.encoder(x)
        zq, commit, idx, ppl = self.quant(z)
        return self.decoder(zq), commit, idx, ppl

    # ---------------- helpers used by the AR pipeline ----------------
    @torch.no_grad()
    def encode(self, x):
        """images -> (indices (B,h,w) long, quantized embeddings (B,h,w,D) float)"""
        z = self.encoder(x)
        zq, _, idx, _ = self.quant(z)
        return idx, zq.permute(0, 2, 3, 1).contiguous()

    @torch.no_grad()
    def lookup(self, idx):
        """indices (B,h,w) -> embeddings (B,h,w,D)"""
        return self.quant.embed[idx]

    @torch.no_grad()
    def decode_indices(self, idx):
        zq = self.lookup(idx).permute(0, 3, 1, 2)
        return self.decoder(zq)

    @torch.no_grad()
    def decode_continuous(self, z, snap=True):
        """
        z: (B,h,w,D) continuous grid produced by the Next-X model.
        snap=True moves every vector to its nearest codebook entry first, so the decoder only
        ever sees inputs it was trained on.
        """
        B, h, w, D = z.shape
        if snap:
            idx = self.quant.nearest(z.reshape(-1, D).float()).view(B, h, w)
            z = self.lookup(idx)
        return self.decoder(z.permute(0, 3, 1, 2).float())


def load_vq(path, device):
    ckpt = torch.load(path, map_location="cpu")
    vq = VQVAE(**ckpt["cfg"])
    vq.load_state_dict(ckpt["model"])
    vq.to(device).eval()
    for p in vq.parameters():
        p.requires_grad_(False)
    return vq
