"""
train_ar.py
-----------
STEP 3: train one autoregressive model on the cached tokenizer features.

All experiments of the project are obtained by changing a few flags:

  1) next-token AR baseline                 --model token
  2) discrete NCL-AR  (Research Q2/R2)      --model token  --ncl
  3) next-cell (Next-X), flow head          --model nextx --cell_size 2
  4) next-cell + NCL                        --model nextx --cell_size 2 --ncl
  5) cell-size study                        --model nextx --cell_size 1 / 2 / 4
  6) regression head (Research Q3)          --model nextx --cell_size 2 --head regress

Example:
    python train_ar.py --feature_dir runs/features --model nextx --cell_size 2 --ncl --out_dir runs/nextx_c2_ncl
"""
import argparse
import json
import os
import time

import torch
from tqdm import tqdm

from models import build_model, make_ema, update_ema
from utils import count_params, get_device, lr_at, seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_dir", type=str, default="runs/features")
    p.add_argument("--out_dir", type=str, required=True)
    # ---- model family ----
    p.add_argument("--model", choices=["token", "nextx"], required=True)
    p.add_argument("--cell_size", type=int, default=2, help="(nextx) cell = cell_size x cell_size latent positions")
    p.add_argument("--head", choices=["flow", "regress"], default="flow", help="(nextx) prediction head")
    p.add_argument("--head_width", type=int, default=512)
    p.add_argument("--head_depth", type=int, default=4)
    p.add_argument("--head_repeat", type=int, default=4, help="(nextx flow) re-use each feature this many times")
    # ---- transformer size ----
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--class_drop", type=float, default=0.1, help="prob. of dropping the label (for classifier-free guidance)")
    # ---- Noisy Context Learning ----
    p.add_argument("--ncl", action="store_true", help="enable Noisy Context Learning")
    p.add_argument("--ncl_mode", choices=["embed", "replace"], default="embed",
                   help="(token model only) 'embed' = Gaussian noise on embeddings, 'replace' = random token swaps")
    p.add_argument("--ncl_max", type=float, default=0.5, help="maximum noise level (noise level ~ U(0, ncl_max))")
    p.add_argument("--ncl_prob", type=float, default=0.5, help="fraction of samples that receive noisy context")
    # ---- optimisation ----
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, seq_val, y_val, device, batch_size, max_batches=20):
    """Validation loss with clean context (no NCL, no label dropout) and a fixed random seed."""
    model.eval()
    losses = []
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(1234)
        for i in range(0, min(len(seq_val), max_batches * batch_size), batch_size):
            s, y = seq_val[i:i + batch_size].to(device), y_val[i:i + batch_size].to(device)
            losses.append(model.loss(s, y, None).item())
    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ------------------------- data -------------------------
    tr = torch.load(f"{args.feature_dir}/features_train.pt")
    va = torch.load(f"{args.feature_dir}/features_val.pt")
    grid_h, grid_w = tr["indices"].shape[1:3]
    embed_dim = tr["zq"].shape[-1]

    cfg = dict(model=args.model, codebook_size=tr["codebook_size"], grid_h=grid_h, grid_w=grid_w,
               embed_dim=embed_dim, num_classes=tr["num_classes"], cell_size=args.cell_size,
               head=args.head, head_width=args.head_width, head_depth=args.head_depth,
               head_repeat=args.head_repeat, dim=args.dim, depth=args.depth, heads=args.heads,
               dropout=args.dropout, class_drop=args.class_drop,
               feat_mean=tr["mean"].tolist(), feat_std=tr["std"].tolist(),
               ncl=args.ncl, ncl_mode=args.ncl_mode, ncl_max=args.ncl_max, ncl_prob=args.ncl_prob)
    model = build_model(cfg).to(device)
    ema = make_ema(model)
    print(f"{args.model} | params: {count_params(model) / 1e6:.1f}M | AR steps per image: {model.seq_len}")

    # Convert the whole dataset to the model's native sequence format once (fast training afterwards).
    with torch.no_grad():
        seq_train = model.prepare(tr["indices"].long(), tr["zq"]).cpu()
        seq_val = model.prepare(va["indices"].long(), va["zq"]).cpu()
    y_train, y_val = tr["labels"], va["labels"]
    if device.type == "cuda" and seq_train.numel() * seq_train.element_size() < 6e9:
        seq_train, y_train = seq_train.to(device), y_train.to(device)  # keep everything on the GPU
    N = len(seq_train)
    steps_per_epoch = N // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    print(f"train samples: {N} | val samples: {len(seq_val)} | steps: {total_steps}")

    ncl = dict(mode=args.ncl_mode, max=args.ncl_max, prob=args.ncl_prob) if args.ncl else None
    if ncl:
        print(f"Noisy Context Learning ON: {ncl}")

    # ---------------------- optimiser -----------------------
    decay, no_decay = [], []
    for n, p_ in model.named_parameters():
        (no_decay if p_.ndim < 2 or "emb" in n else decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))

    log = dict(args=vars(args), train=[], val=[], params=count_params(model), seq_len=model.seq_len)
    step, t0 = 0, time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(N, device=seq_train.device)
        run_loss, run_n = 0.0, 0
        pbar = tqdm(range(steps_per_epoch), desc=f"epoch {epoch}/{args.epochs}")
        for b in pbar:
            ids = perm[b * args.batch_size:(b + 1) * args.batch_size]
            seq, y = seq_train[ids].to(device), y_train[ids].to(device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, args.lr, args.warmup_steps)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model.loss(seq, y, ncl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            update_ema(ema, model, min(args.ema, (1 + step) / (10 + step)))
            step += 1
            run_loss += loss.item()
            run_n += 1
            if step % args.log_every == 0:
                log["train"].append((step, run_loss / run_n))
                pbar.set_postfix(loss=f"{run_loss / run_n:.4f}")
                run_loss, run_n = 0.0, 0

        val_loss = evaluate(model, seq_val, y_val, device, args.batch_size)
        log["val"].append((step, val_loss))
        log["train_time_sec"] = time.time() - t0
        print(f"[epoch {epoch}] val loss (clean context) = {val_loss:.4f} | elapsed {log['train_time_sec'] / 60:.1f} min")
        torch.save(dict(cfg=cfg, model=model.state_dict(), ema=ema.state_dict(), step=step, log=log),
                   f"{args.out_dir}/last.pt")
        with open(f"{args.out_dir}/log.json", "w") as f:
            json.dump(log, f)
    print(f"done. checkpoint: {args.out_dir}/last.pt")


if __name__ == "__main__":
    main()
