"""
train_vqvae.py
--------------
STEP 1: train the image tokenizer (VQ-VAE) on the ImageNet(-subset) training images.

Example (Imagenette, 128x128 images -> 16x16 token grid):
    python train_vqvae.py --data_root data/imagenette2-160 --image_size 128 --downsample 8 \
        --epochs 30 --out_dir runs/vqvae

Quick smoke test (no dataset needed):
    python train_vqvae.py --synthetic --image_size 64 --downsample 4 --epochs 2 --out_dir runs/vqvae_test
"""
import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import build_dataset, denorm
from utils import get_device, save_grid, seed_everything
from vqvae import VQVAE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="data/imagenette2-160")
    p.add_argument("--synthetic", action="store_true", help="use fake data (smoke test only)")
    p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--downsample", type=int, default=8, help="128/8 -> 16x16 grid; use 16 for 256px images")
    p.add_argument("--codebook_size", type=int, default=1024)
    p.add_argument("--embed_dim", type=int, default=32)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--max_per_class", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="runs/vqvae")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    use_amp = device.type == "cuda"

    train_ds = build_dataset(args.data_root, "train", args.image_size, args.synthetic, flip=True,
                             max_per_class=args.max_per_class)
    val_ds = build_dataset(args.data_root, "val", args.image_size, args.synthetic, flip=False,
                           max_per_class=args.max_per_class)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=0 if args.synthetic else args.num_workers, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0 if args.synthetic else args.num_workers)
    print(f"train images: {len(train_ds)} | val images: {len(val_ds)}")

    model = VQVAE(args.image_size, args.downsample, args.codebook_size, args.embed_dim, args.base_ch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    print(f"token grid: {model.grid}x{model.grid} = {model.grid ** 2} tokens per image")

    log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_dl, desc=f"epoch {epoch}/{args.epochs}")
        for x, _ in pbar:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                rec, commit, _, ppl = model(x)
            rec = rec.float()
            rec_loss = F.l1_loss(rec, x) + F.mse_loss(rec, x)
            loss = rec_loss + commit
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            pbar.set_postfix(rec=f"{rec_loss.item():.4f}", ppl=f"{ppl.item():.0f}")

        # ---- validation: reconstruction error + codebook usage ----
        model.eval()
        errs, ppls = [], []
        with torch.no_grad():
            for i, (x, _) in enumerate(val_dl):
                x = x.to(device)
                rec, _, _, ppl = model(x)
                errs.append(F.mse_loss(rec, x).item())
                ppls.append(ppl.item())
                if i == 0:
                    save_grid(torch.cat([denorm(x[:16]), denorm(rec[:16])]),
                              f"{args.out_dir}/recon_epoch{epoch:03d}.png", nrow=16)
        val_mse, val_ppl = sum(errs) / len(errs), sum(ppls) / len(ppls)
        print(f"[epoch {epoch}] val MSE = {val_mse:.5f} | codebook perplexity = {val_ppl:.0f}/{args.codebook_size}")
        log.append(dict(epoch=epoch, val_mse=val_mse, perplexity=val_ppl))
        torch.save(dict(cfg=model.cfg, model=model.state_dict(), log=log), f"{args.out_dir}/vqvae.pt")

    print(f"saved tokenizer to {args.out_dir}/vqvae.pt")


if __name__ == "__main__":
    main()
