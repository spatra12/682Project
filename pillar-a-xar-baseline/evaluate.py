"""
evaluate.py
-----------
STEP 4: quantitative evaluation of a trained model.

Measures
  * FID  (Frechet Inception Distance)  vs. real validation images       (lower = better)
  * IS   (Inception Score)                                              (higher = better)
  * inference latency: seconds per generated image and number of AR steps (N for tokens, M for cells)

Example:
    python evaluate.py --ckpt runs/token/last.pt --vq_ckpt runs/vqvae/vqvae.pt \
        --data_root data/imagenette2-160 --num_samples 5000

Reference "upper bound" (how good can ANY model be given our tokenizer?):
    python evaluate.py --mode vq_recon --vq_ckpt runs/vqvae/vqvae.pt --data_root data/imagenette2-160 \
        --out_dir runs/vqvae

Notes: FID is only meaningful with several thousand samples (>= 5000 recommended).
The first call downloads the Inception weights (internet needed once).
"""
import argparse
import json
import os

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from data import build_dataset, denorm
from models import load_ar
from utils import Timer, get_device, save_grid, seed_everything
from vqvae import load_vq


def make_metrics(device):
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.inception import InceptionScore
    except ImportError:
        print("WARNING: torchmetrics / torch-fidelity not installed -> FID and IS will be skipped.")
        return None, None
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)   # inputs: floats in [0,1]
    isc = InceptionScore(normalize=True).to(device)
    return fid, isc


def add_real_images(fid, ds, device, image_size, batch_size, synthetic, num_workers):
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0 if synthetic else num_workers)
    for x, _ in tqdm(dl, desc="real images -> Inception"):
        fid.update(denorm(x.to(device)), real=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["generate", "vq_recon"], default="generate")
    p.add_argument("--ckpt", default=None, help="AR checkpoint (mode=generate)")
    p.add_argument("--vq_ckpt", default="runs/vqvae/vqvae.pt")
    p.add_argument("--data_root", default="data/imagenette2-160")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--real_split", default="val")
    p.add_argument("--num_samples", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=100)
    p.add_argument("--cfg_scale", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--flow_steps", type=int, default=25)
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--out_dir", default=None, help="default: folder of the checkpoint")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    vq = load_vq(args.vq_ckpt, device)
    image_size = vq.cfg["image_size"]
    fid, isc = make_metrics(device)
    real_ds = build_dataset(args.data_root, args.real_split, image_size, args.synthetic)
    results = {}

    # ----------------------------------------------------------------------------------
    if args.mode == "vq_recon":
        out_dir = args.out_dir or os.path.dirname(args.vq_ckpt)
        if fid is not None:
            add_real_images(fid, real_ds, device, image_size, args.batch_size, args.synthetic, args.num_workers)
        dl = DataLoader(real_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0 if args.synthetic else args.num_workers)
        with torch.no_grad():
            for x, _ in tqdm(dl, desc="reconstructions"):
                rec = denorm(vq(x.to(device))[0])
                if fid is not None:
                    fid.update(rec, real=False)
                    isc.update(rec)
        name = "metrics_vq_recon.json"
    # ----------------------------------------------------------------------------------
    else:
        assert args.ckpt, "--ckpt is required for mode=generate"
        model, cfg, _ = load_ar(args.ckpt, device, use_ema=not args.no_ema)
        out_dir = args.out_dir or os.path.dirname(args.ckpt)
        if fid is not None:
            add_real_images(fid, real_ds, device, image_size, args.batch_size, args.synthetic, args.num_workers)
        num_classes = cfg["num_classes"]
        gen_time, n_done, first_grid = 0.0, 0, None
        pbar = tqdm(total=args.num_samples, desc="generating")
        while n_done < args.num_samples:
            b = min(args.batch_size, args.num_samples - n_done)
            y = (torch.arange(n_done, n_done + b, device=device) % num_classes)  # classes used uniformly
            with Timer(device) as t:
                seq = model.generate(y, cfg_scale=args.cfg_scale, temperature=args.temperature,
                                     top_k=args.top_k, flow_steps=args.flow_steps)
            gen_time += t.elapsed          # time of the AR sampling loop only (decoding excluded)
            imgs = denorm(model.decode(seq, vq))
            if first_grid is None:
                first_grid = imgs[:32].cpu()
            if fid is not None:
                fid.update(imgs, real=False)
                isc.update(imgs)
            n_done += b
            pbar.update(b)
        pbar.close()
        save_grid(first_grid, f"{out_dir}/samples_cfg{args.cfg_scale}.png", nrow=8)
        results.update(ar_steps=model.seq_len, sec_per_image=gen_time / n_done,
                       sec_per_batch=gen_time / n_done * args.batch_size,
                       cfg_scale=args.cfg_scale, num_samples=n_done, batch_size=args.batch_size)
        name = f"metrics_cfg{args.cfg_scale}.json"

    if fid is not None:
        results["FID"] = float(fid.compute())
        is_mean, is_std = isc.compute()
        results["IS"], results["IS_std"] = float(is_mean), float(is_std)
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/{name}", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
