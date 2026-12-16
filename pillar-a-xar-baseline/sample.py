"""
sample.py
---------
Generate a grid of images from a trained AR model (for qualitative comparison).

Example:
    python sample.py --ckpt runs/nextx_c2/last.pt --vq_ckpt runs/vqvae/vqvae.pt \
        --per_class 4 --out runs/nextx_c2/samples.png
"""
import argparse

import torch

from data import denorm
from models import load_ar
from utils import Timer, get_device, save_grid, seed_everything
from vqvae import load_vq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vq_ckpt", default="runs/vqvae/vqvae.pt")
    p.add_argument("--out", default="samples.png")
    p.add_argument("--classes", type=int, nargs="*", default=None, help="class ids (default: all)")
    p.add_argument("--per_class", type=int, default=4)
    p.add_argument("--cfg_scale", type=float, default=1.0, help="classifier-free guidance (1.0 = off)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0, help="(token model) 0 = off")
    p.add_argument("--flow_steps", type=int, default=25, help="(nextx flow head) Euler steps per cell")
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    vq = load_vq(args.vq_ckpt, device)
    model, cfg, _ = load_ar(args.ckpt, device, use_ema=not args.no_ema)

    classes = args.classes if args.classes else list(range(cfg["num_classes"]))
    y = torch.tensor([c for c in classes for _ in range(args.per_class)], device=device)
    with Timer(device) as t:
        seq = model.generate(y, cfg_scale=args.cfg_scale, temperature=args.temperature,
                             top_k=args.top_k, flow_steps=args.flow_steps)
    imgs = denorm(model.decode(seq, vq))
    save_grid(imgs.cpu(), args.out, nrow=args.per_class)
    print(f"saved {len(y)} images to {args.out} ({t.elapsed:.1f}s, {model.seq_len} AR steps)")


if __name__ == "__main__":
    main()
