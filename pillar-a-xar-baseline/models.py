"""
models.py
---------
The two autoregressive model families of the project.

(A) TokenAR  -- standard DISCRETE next-token prediction (the baseline).
      sequence of N = h*w discrete tokens, trained with cross-entropy:
          L_token = - sum_i log P(x_i | x_<i)

(B) NextXAR  -- CONTINUOUS next-X (next-cell) prediction, in the spirit of xAR.
      The latent grid is cut into cells of (c x c) positions. One cell = one "entity X".
      Sequence length is M = N / c^2 (much shorter than N).
      A causal transformer reads previous cells and produces a feature z_i; a small head then
      predicts the continuous cell X_i from z_i. Two heads are available:
         head="flow"    : flow-matching head (xAR default) -> can SAMPLE diverse cells
         head="regress" : plain MSE regression  ||F(X_<i) - X_i||^2  (the L_patch of the proposal)

Noisy Context Learning (NCL), applied to BOTH families (only during training):
      the model sees a NOISY version of the context but must still predict the CLEAN target.
      At inference the context is the model's own (imperfect) output, so training on noisy context
      makes the model robust to its own mistakes = reduces exposure bias.

Common API (so train / sample / evaluate / exposure-gap scripts work for both families):
      model.prepare(idx, zq)            dataset batch -> native sequence
      model.loss(seq, y, ncl)           training loss
      model.hidden(seq, y)              teacher-forced hidden features (B, L, dim)
      model.generate(y, ...)            free-running sampling -> native sequence
      model.decode(seq, vq)             native sequence -> images in [-1, 1]
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================================
#  Shared causal transformer
# =====================================================================================
class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, L, C = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        # is_causal=True -> token i can only look at positions <= i
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, L, C))


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class CausalTransformer(nn.Module):
    def __init__(self, dim, depth, heads, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, std=0.02)


def _top_k_filter(logits, k):
    if k and k > 0:
        v, _ = torch.topk(logits, min(k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[:, -1:], float("-inf"))
    return logits


# =====================================================================================
#  (A) Discrete next-token AR (baseline) + optional discrete NCL
# =====================================================================================
class TokenAR(nn.Module):
    kind = "token"

    def __init__(self, vocab_size, grid_h, grid_w, num_classes, dim=512, depth=8, heads=8,
                 dropout=0.0, class_drop=0.1):
        super().__init__()
        self.vocab_size, self.grid_h, self.grid_w = vocab_size, grid_h, grid_w
        self.seq_len = grid_h * grid_w
        self.num_classes, self.class_drop = num_classes, class_drop
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.cls_emb = nn.Embedding(num_classes + 1, dim)  # last row = "no class" (for classifier-free guidance)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_len, dim))
        self.backbone = CausalTransformer(dim, depth, heads, dropout)
        self.head = nn.Linear(dim, vocab_size)
        self.apply(_init_weights)
        nn.init.normal_(self.pos_emb, std=0.02)

    # ---- data -> native sequence ----
    def prepare(self, idx, zq):
        return idx.reshape(idx.size(0), -1).long()  # (B, N) raster-scan order

    # ---- input construction ----
    def _inputs(self, ctx_tokens, y, ncl=None):
        """
        Input at position 0 = class embedding (acts like a start token).
        Input at position i>0 = embedding of token i-1.   Hidden state at position i predicts token i.
        """
        emb = self.tok_emb(ctx_tokens)
        if ncl is not None and ctx_tokens.size(1) > 0:
            emb = self._noisy_context(ctx_tokens, emb, ncl)
        bos = self.cls_emb(y).unsqueeze(1)
        x = torch.cat([bos, emb], dim=1)
        return x + self.pos_emb[:, : x.size(1)]

    def _noisy_context(self, tokens, emb, ncl):
        """Discrete NCL. Per sample a noise level is drawn from U(0, ncl_max); the context is corrupted."""
        B, L = tokens.shape
        dev = tokens.device
        level = torch.rand(B, device=dev) * ncl["max"]
        level = level * (torch.rand(B, device=dev) < ncl["prob"]).float()  # some samples stay clean
        if ncl["mode"] == "replace":
            # each context token is replaced by a random token with probability = level
            mask = torch.rand(B, L, device=dev) < level[:, None]
            rand_tok = torch.randint(0, self.vocab_size, (B, L), device=dev)
            return self.tok_emb(torch.where(mask, rand_tok, tokens))
        # "embed": add Gaussian noise to the token embeddings (scaled by their typical magnitude)
        rms = emb.detach().pow(2).mean().sqrt()
        return emb + level[:, None, None] * rms * torch.randn_like(emb)

    def _maybe_drop_class(self, y):
        if self.training and self.class_drop > 0:
            drop = torch.rand(y.size(0), device=y.device) < self.class_drop
            y = torch.where(drop, torch.full_like(y, self.num_classes), y)
        return y

    # ---- training / analysis ----
    def hidden(self, seq, y):
        return self.backbone(self._inputs(seq[:, :-1], y))

    def logits(self, seq, y):
        return self.head(self.hidden(seq, y))

    def loss(self, seq, y, ncl=None):
        y = self._maybe_drop_class(y)
        h = self.backbone(self._inputs(seq[:, :-1], y, ncl))
        logits = self.head(h)
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), seq.reshape(-1))

    # ---- sampling ----
    @torch.no_grad()
    def generate(self, y, cfg_scale=1.0, temperature=1.0, top_k=0, **unused):
        B, dev = y.size(0), y.device
        use_cfg = cfg_scale != 1.0
        y_all = torch.cat([y, torch.full_like(y, self.num_classes)]) if use_cfg else y
        seq = torch.zeros(B, 0, dtype=torch.long, device=dev)
        for _ in range(self.seq_len):
            ctx = torch.cat([seq, seq]) if use_cfg else seq
            h = self.backbone(self._inputs(ctx, y_all))[:, -1]
            logits = self.head(h)
            if use_cfg:
                cond, uncond = logits.chunk(2)
                logits = uncond + cfg_scale * (cond - uncond)
            logits = _top_k_filter(logits / max(temperature, 1e-5), top_k)
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            seq = torch.cat([seq, nxt], dim=1)
        return seq

    @torch.no_grad()
    def decode(self, seq, vq):
        return vq.decode_indices(seq.view(-1, self.grid_h, self.grid_w))


# =====================================================================================
#  (B) Continuous Next-X AR  (flow-matching head, optional NCL)
# =====================================================================================
class TimestepEmbedder(nn.Module):
    def __init__(self, width, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
        args = (t[:, None] * 1000.0) * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class AdaLNResBlock(nn.Module):
    """MLP block whose normalisation is modulated by the condition (transformer feature + time)."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class FlowHead(nn.Module):
    """Predicts the flow-matching velocity v(x_t, t | z) for one cell."""

    def __init__(self, cell_dim, cond_dim, width=512, depth=4):
        super().__init__()
        self.in_proj = nn.Linear(cell_dim, width)
        self.t_embed = TimestepEmbedder(width)
        self.c_proj = nn.Linear(cond_dim, width)
        self.blocks = nn.ModuleList([AdaLNResBlock(width) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, cell_dim)
        for m in (self.out_ada[1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x_t, t, z):
        h = self.in_proj(x_t)
        c = self.t_embed(t) + self.c_proj(z)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.out_ada(c).chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + scale) + shift)


class RegressHead(nn.Module):
    """Deterministic head: z -> predicted cell (used with the plain MSE loss)."""

    def __init__(self, cell_dim, cond_dim, width=512, depth=3):
        super().__init__()
        layers, d = [], cond_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.GELU()]
            d = width
        layers.append(nn.Linear(d, cell_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class NextXAR(nn.Module):
    kind = "nextx"

    def __init__(self, grid_h, grid_w, embed_dim, cell_size, num_classes, dim=512, depth=8, heads=8,
                 head_type="flow", head_width=512, head_depth=4, head_repeat=4, dropout=0.0,
                 class_drop=0.1, feat_mean=None, feat_std=None):
        super().__init__()
        assert grid_h % cell_size == 0 and grid_w % cell_size == 0, "cell_size must divide the token grid"
        self.grid_h, self.grid_w, self.embed_dim, self.cell = grid_h, grid_w, embed_dim, cell_size
        self.gh, self.gw = grid_h // cell_size, grid_w // cell_size
        self.seq_len = self.gh * self.gw                       # M  (number of AR steps)
        self.cell_dim = cell_size * cell_size * embed_dim
        self.num_classes, self.class_drop = num_classes, class_drop
        self.head_type, self.head_repeat = head_type, head_repeat

        # per-channel normalisation statistics of the latent embeddings (stored in the checkpoint)
        mean = torch.zeros(embed_dim) if feat_mean is None else torch.as_tensor(feat_mean).float()
        std = torch.ones(embed_dim) if feat_std is None else torch.as_tensor(feat_std).float()
        self.register_buffer("feat_mean", mean)
        self.register_buffer("feat_std", std)

        self.in_proj = nn.Linear(self.cell_dim, dim)
        self.cls_emb = nn.Embedding(num_classes + 1, dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_len, dim))
        self.backbone = CausalTransformer(dim, depth, heads, dropout)
        if head_type == "flow":
            self.head = FlowHead(self.cell_dim, dim, head_width, head_depth)
        elif head_type == "regress":
            self.head = RegressHead(self.cell_dim, dim, head_width, max(head_depth - 1, 1))
        else:
            raise ValueError(head_type)
        self.in_proj.apply(_init_weights)
        self.cls_emb.apply(_init_weights)
        nn.init.normal_(self.pos_emb, std=0.02)

    # ---- grid <-> cells ----
    def grid_to_cells(self, grid):
        """(B,h,w,D) raw embeddings -> (B,M,cell_dim) normalised cells (raster order over cells)."""
        B, h, w, D = grid.shape
        c = self.cell
        g = (grid.float() - self.feat_mean) / self.feat_std
        g = g.view(B, self.gh, c, self.gw, c, D).permute(0, 1, 3, 2, 4, 5)
        return g.reshape(B, self.seq_len, self.cell_dim)

    def cells_to_grid(self, cells):
        """(B,M,cell_dim) normalised cells -> (B,h,w,D) raw embeddings."""
        B = cells.size(0)
        c, D = self.cell, self.embed_dim
        g = cells.view(B, self.gh, self.gw, c, c, D).permute(0, 1, 3, 2, 4, 5)
        g = g.reshape(B, self.grid_h, self.grid_w, D)
        return g * self.feat_std + self.feat_mean

    def prepare(self, idx, zq):
        return self.grid_to_cells(zq)

    # ---- input construction ----
    def _inputs(self, ctx_cells, y, ncl=None):
        """Position 0 = class embedding; position i>0 = projected cell i-1."""
        if ncl is not None and ctx_cells.size(1) > 0:
            ctx_cells = self._noisy_context(ctx_cells, ncl)
        bos = self.cls_emb(y).unsqueeze(1)
        x = torch.cat([bos, self.in_proj(ctx_cells)], dim=1)
        return x + self.pos_emb[:, : x.size(1)]

    @staticmethod
    def _noisy_context(cells, ncl):
        """
        Continuous NCL (flow-style interpolation to noise):
            x_noisy = (1 - s) * x + s * eps,    s ~ U(0, ncl_max) per sample, eps ~ N(0, I)
        """
        B = cells.size(0)
        dev = cells.device
        s = torch.rand(B, device=dev) * ncl["max"]
        s = s * (torch.rand(B, device=dev) < ncl["prob"]).float()
        s = s[:, None, None]
        return (1 - s) * cells + s * torch.randn_like(cells)

    def _maybe_drop_class(self, y):
        if self.training and self.class_drop > 0:
            drop = torch.rand(y.size(0), device=y.device) < self.class_drop
            y = torch.where(drop, torch.full_like(y, self.num_classes), y)
        return y

    # ---- training / analysis ----
    def hidden(self, seq, y):
        return self.backbone(self._inputs(seq[:, :-1], y))

    def loss(self, seq, y, ncl=None):
        y = self._maybe_drop_class(y)
        z = self.backbone(self._inputs(seq[:, :-1], y, ncl))          # (B, M, dim)
        z = z.reshape(-1, z.size(-1))
        x1 = seq.reshape(-1, self.cell_dim)                            # clean targets
        if self.head_type == "regress":
            return F.mse_loss(self.head(z), x1)
        # flow matching: x_t = t*x1 + (1-t)*eps, target velocity = x1 - eps.
        # Each transformer feature is reused `head_repeat` times with different (t, eps) = cheap extra signal.
        r = self.head_repeat
        z, x1 = z.repeat(r, 1), x1.repeat(r, 1)
        eps = torch.randn_like(x1)
        t = torch.rand(x1.size(0), device=x1.device)
        x_t = t[:, None] * x1 + (1 - t[:, None]) * eps
        pred = self.head(x_t, t, z)
        return F.mse_loss(pred, x1 - eps)

    # ---- sampling ----
    def _sample_cell(self, z, cfg_scale, flow_steps, temperature):
        use_cfg = cfg_scale != 1.0
        if self.head_type == "regress":
            out = self.head(z)
            if use_cfg:
                cond, uncond = out.chunk(2)
                out = uncond + cfg_scale * (cond - uncond)
            return out
        B = z.size(0) // 2 if use_cfg else z.size(0)
        x = torch.randn(B, self.cell_dim, device=z.device) * temperature
        dt = 1.0 / flow_steps
        for k in range(flow_steps):                                    # Euler integration noise -> data
            t = torch.full((z.size(0),), k * dt, device=z.device)
            xin = torch.cat([x, x]) if use_cfg else x
            v = self.head(xin, t, z)
            if use_cfg:
                v_c, v_u = v.chunk(2)
                v = v_u + cfg_scale * (v_c - v_u)
            x = x + v * dt
        return x

    @torch.no_grad()
    def generate(self, y, cfg_scale=1.0, temperature=1.0, flow_steps=25, **unused):
        B, dev = y.size(0), y.device
        use_cfg = cfg_scale != 1.0
        y_all = torch.cat([y, torch.full_like(y, self.num_classes)]) if use_cfg else y
        seq = torch.zeros(B, 0, self.cell_dim, device=dev)
        for _ in range(self.seq_len):
            ctx = torch.cat([seq, seq]) if use_cfg else seq
            z = self.backbone(self._inputs(ctx, y_all))[:, -1]
            cell = self._sample_cell(z, cfg_scale, flow_steps, temperature)
            seq = torch.cat([seq, cell.unsqueeze(1)], dim=1)
        return seq

    @torch.no_grad()
    def decode(self, seq, vq):
        return vq.decode_continuous(self.cells_to_grid(seq), snap=True)


# =====================================================================================
#  Build / load helpers
# =====================================================================================
def build_model(cfg):
    """cfg is a plain dict (stored inside every checkpoint) describing the model."""
    if cfg["model"] == "token":
        return TokenAR(cfg["codebook_size"], cfg["grid_h"], cfg["grid_w"], cfg["num_classes"],
                       cfg["dim"], cfg["depth"], cfg["heads"], cfg["dropout"], cfg["class_drop"])
    return NextXAR(cfg["grid_h"], cfg["grid_w"], cfg["embed_dim"], cfg["cell_size"], cfg["num_classes"],
                   cfg["dim"], cfg["depth"], cfg["heads"], cfg["head"], cfg["head_width"],
                   cfg["head_depth"], cfg["head_repeat"], cfg["dropout"], cfg["class_drop"],
                   cfg.get("feat_mean"), cfg.get("feat_std"))


def load_ar(path, device, use_ema=True):
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(ckpt["cfg"])
    model.load_state_dict(ckpt["ema"] if (use_ema and ckpt.get("ema") is not None) else ckpt["model"])
    return model.to(device).eval(), ckpt["cfg"], ckpt.get("log")


def make_ema(model):
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1 - decay)
