"""
exposure_gap.py
---------------
Research Question 3: quantify EXPOSURE BIAS step by step.

For every AR step i we compare
   * teacher-forced prediction : the model sees the GROUND-TRUTH context  X*_<i  (a real image)
   * free-running prediction   : the model sees ITS OWN generated context X^_<i  (what happens at inference)
and measure how far apart the two predictions are:

     Delta_i = || F(X^_<i) - F(X*_<i) ||_2^2          (F = the model's hidden feature at step i)

For the discrete token model we additionally report the KL divergence between the two predicted
token distributions:  KL( P(x_i | X*_<i) || P(x_i | X^_<i) ).

Because the real image and the generated image are different pictures (same class), part of Delta_i is
just natural image variation. We therefore also compute a REFERENCE gap between two different REAL images
of the same class, and report   ratio_i = Delta_i / reference_i.
A ratio close to 1 means "free-running context looks like real context" (little exposure bias);
a ratio that grows with i means errors accumulate.

Positions are reported on a normalised axis (i / sequence length) so that models with different
sequence lengths (256 tokens vs 64 cells) can be compared in one plot.

Example:
    python exposure_gap.py --ckpt runs/nextx_c2/last.pt --feature_dir runs/features --num_samples 500
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from models import load_ar
from utils import get_device, seed_everything


@torch.no_grad()
def batched_hidden(model, seq, y, bs):
    return torch.cat([model.hidden(seq[i:i + bs], y[i:i + bs]).float() for i in range(0, len(seq), bs)])


@torch.no_grad()
def batched_logits(model, seq, y, bs):
    return torch.cat([model.logits(seq[i:i + bs], y[i:i + bs]).float() for i in range(0, len(seq), bs)])


def kl_per_step(logits_p, logits_q):
    """mean over samples of KL(p || q) at every step. logits: (B, L, V) -> (L,)"""
    lp, lq = F.log_softmax(logits_p, -1), F.log_softmax(logits_q, -1)
    return (lp.exp() * (lp - lq)).sum(-1).mean(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--feature_dir", default="runs/features")
    p.add_argument("--num_samples", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--cfg_scale", type=float, default=1.0, help="keep 1.0 to measure the raw model")
    p.add_argument("--flow_steps", type=int, default=25)
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    model, cfg, _ = load_ar(args.ckpt, device, use_ema=not args.no_ema)
    va = torch.load(f"{args.feature_dir}/features_val.pt")
    labels = va["labels"]

    # ---- pick, for every requested class slot, two DIFFERENT real validation images of that class ----
    by_class = {c: (labels == c).nonzero().flatten().tolist() for c in range(cfg["num_classes"])}
    by_class = {c: v for c, v in by_class.items() if len(v) > 0}
    classes = sorted(by_class)
    rng = np.random.RandomState(args.seed)
    y_list, i_real, i_ref = [], [], []
    for k in range(args.num_samples):
        c = classes[k % len(classes)]
        a, b = rng.choice(by_class[c], size=2, replace=len(by_class[c]) < 2)
        y_list.append(c), i_real.append(a), i_ref.append(b)
    y = torch.tensor(y_list, device=device)
    i_real, i_ref = torch.tensor(i_real), torch.tensor(i_ref)

    seq_real = model.prepare(va["indices"][i_real].long(), va["zq"][i_real]).to(device)
    seq_ref = model.prepare(va["indices"][i_ref].long(), va["zq"][i_ref]).to(device)

    # ---- free-running generation (the model's own context) ----
    seq_free = torch.cat([model.generate(y[i:i + args.batch_size], cfg_scale=args.cfg_scale,
                                         flow_steps=args.flow_steps)
                          for i in range(0, len(y), args.batch_size)])

    h_tf = batched_hidden(model, seq_real, y, args.batch_size)    # teacher-forced
    h_free = batched_hidden(model, seq_free, y, args.batch_size)  # free-running
    h_ref = batched_hidden(model, seq_ref, y, args.batch_size)    # real-vs-real reference

    gap = (h_free - h_tf).pow(2).sum(-1).mean(0).cpu().numpy()    # Delta_i
    ref = (h_ref - h_tf).pow(2).sum(-1).mean(0).cpu().numpy()     # reference gap
    ratio = gap / np.maximum(ref, 1e-12)

    L = len(gap)
    pos = (np.arange(L) + 1) / L
    slope = float(np.polyfit(pos, ratio, 1)[0])                   # growth rate of the ratio along the sequence
    out = dict(model=cfg["model"], cell_size=cfg.get("cell_size"), head=cfg.get("head"), ncl=cfg.get("ncl"),
               seq_len=L, position=pos.tolist(), gap=gap.tolist(), reference=ref.tolist(),
               ratio=ratio.tolist(), ratio_mean=float(ratio.mean()), ratio_slope=slope)

    if cfg["model"] == "token":
        lg_tf = batched_logits(model, seq_real, y, args.batch_size)
        lg_free = batched_logits(model, seq_free, y, args.batch_size)
        lg_ref = batched_logits(model, seq_ref, y, args.batch_size)
        kl = kl_per_step(lg_tf, lg_free).cpu().numpy()
        kl_ref = kl_per_step(lg_tf, lg_ref).cpu().numpy()
        out.update(kl=kl.tolist(), kl_reference=kl_ref.tolist(),
                   kl_ratio=(kl / np.maximum(kl_ref, 1e-12)).tolist())

    path = os.path.join(os.path.dirname(args.ckpt), "exposure_gap.json")
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"mean ratio = {out['ratio_mean']:.3f} | slope along sequence = {slope:.3f}  (saved {path})")
    print("lower mean ratio and a flatter slope = less exposure bias")


if __name__ == "__main__":
    main()
