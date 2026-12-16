"""
extract_features.py
-------------------
STEP 2: run the trained tokenizer ONCE over the whole dataset and cache the result.
Training the AR models then only needs these small tensors, not the images (much faster).

For every image we store
    indices : (h, w)    int16   discrete tokens           (next-token AR baseline)
    zq      : (h, w, D) float16 codebook embeddings        (continuous Next-X model)
    labels  : class id
plus per-channel mean / std of zq (computed on the training set) used for normalisation.

Example:
    python extract_features.py --vq_ckpt runs/vqvae/vqvae.pt --data_root data/imagenette2-160 \
        --out_dir runs/features
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import build_dataset
from utils import get_device
from vqvae import load_vq


@torch.no_grad()
def encode_split(vq, dl, device, with_flip):
    all_idx, all_zq, all_y = [], [], []
    for x, y in tqdm(dl):
        x = x.to(device)
        views = [x, torch.flip(x, dims=[3])] if with_flip else [x]  # horizontal-flip augmentation
        for v in views:
            idx, zq = vq.encode(v)
            all_idx.append(idx.cpu().to(torch.int16))
            all_zq.append(zq.cpu().to(torch.float16))
            all_y.append(y.clone())
    return torch.cat(all_idx), torch.cat(all_zq), torch.cat(all_y).long()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vq_ckpt", type=str, default="runs/vqvae/vqvae.pt")
    p.add_argument("--data_root", type=str, default="data/imagenette2-160")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--max_per_class", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--no_flip", action="store_true", help="do not add flipped copies of training images")
    p.add_argument("--out_dir", type=str, default="runs/features")
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    vq = load_vq(args.vq_ckpt, device)
    image_size = vq.cfg["image_size"]

    stats = None
    for split in ["train", "val"]:
        ds = build_dataset(args.data_root, split, image_size, args.synthetic, flip=False,
                           max_per_class=args.max_per_class)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0 if args.synthetic else args.num_workers)
        idx, zq, y = encode_split(vq, dl, device, with_flip=(split == "train" and not args.no_flip))
        if split == "train":
            flat = zq.float().reshape(-1, zq.shape[-1])
            stats = dict(mean=flat.mean(0), std=flat.std(0) + 1e-6)
        torch.save(dict(indices=idx, zq=zq, labels=y, num_classes=int(ds.num_classes),
                        codebook_size=vq.codebook_size, mean=stats["mean"], std=stats["std"]),
                   f"{args.out_dir}/features_{split}.pt")
        print(f"{split}: {len(idx)} samples, token grid {tuple(idx.shape[1:])}, latent dim {zq.shape[-1]}")


if __name__ == "__main__":
    main()
