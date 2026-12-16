#!/usr/bin/env python3
"""Exposure-bias evaluation for LlamaGen checkpoints (baseline or NCL).

Run ON the Colab VM, with PYTHONPATH pointing at your NCL copy of LlamaGen. It
handles baseline checkpoints too, because NCL is off unless the checkpoint has
NCL layers:

    export PYTHONPATH=/content/drive/MyDrive/cs682/682_final_project/LlamaGen_NCL
    python3 eval_rollout.py --ckpt BASELINE.pt --name baseline --val-codes VAL_CODES_DIR
    python3 eval_rollout.py --ckpt NCL.pt      --name ncl      --val-codes VAL_CODES_DIR

VAL_CODES_DIR holds Imagenette *validation* codes from extract_codes_c2i.py run
on imagenette2-320/val WITHOUT --ten-crop. Each file is (1, 2, 256): the plain
centre crop and its mirror image. The plain one is used.

Metrics (per prefix length k; L = 256 tokens per image):
  tf_loss, perplexity       teacher-forced cross-entropy over all L positions, exp(loss)
  tf_top1/5_acc             teacher-forced next-token accuracy, all positions
  rollout_nll               the model sees the true first k tokens, then generates the rest
                            itself. At each later position j > k, NLL of the TRUE token
                            given the model's OWN earlier tokens.
  tf_nll_cont               teacher-forced NLL on the same positions (j > k)
  exposure_gap_nll          rollout_nll - tf_nll_cont   (smaller = less exposure bias)
  rollout_top1/5_acc        accuracy on the true token during the rollout (j > k)
  tf_top1/5_cont            teacher-forced accuracy on the same positions, for reference
  rollout_drift_mean/final  fraction of generated tokens != true token (mean over j >= k;
                            last position)
  codebook_drift_mean/final cosine distance between the VQ codebook vectors of generated
                            and true tokens (more informative than the exact-match rate)
  psnr_cont                 PSNR (dB) of the decoded rollout vs the decoded true tokens,
                            on the image rows after the prefix
  tokens_per_sec            generation throughput (full 256-token images, LlamaGen's
                            generate(), --bench-cfg guidance)
  rollout_ms_per_sample     milliseconds to generate one image

Generated tokens use --decode sample (temperature, top-k) or greedy, with a fixed
--seed. Use identical settings for every model you compare. The NLL is always scored
with the conditional (unguided) model. --cfg > 1 only changes which tokens get generated.

Outputs, in --out-dir:
  eval_metrics.csv                  one row per (model, prefix): append-only, for your table
  NAME_k{k}_per_position.csv        per-position curves (for plot_eval.py)
  NAME_metrics.json                 everything, including settings
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from autoregressive.models.gpt import GPT_models
    from autoregressive.models.generate import generate
except ImportError:
    sys.exit("Can't import LlamaGen. Set PYTHONPATH to your LlamaGen_NCL folder, e.g.\n"
             "  export PYTHONPATH=/content/drive/MyDrive/cs682/682_final_project/LlamaGen_NCL")


# ----------------------------------------------------------------------------- data
def load_val_codes(code_dir, image_size, limit):
    root = Path(code_dir)
    cdir, ldir = root / f"imagenet{image_size}_codes", root / f"imagenet{image_size}_labels"
    if not cdir.is_dir() or not ldir.is_dir():
        sys.exit(f"Validation codes not found: expected {cdir} and {ldir}")
    n = len(list(cdir.glob("*.npy")))
    if limit:
        n = min(n, limit)
    codes, labels = [], []
    for i in range(n):
        c = np.load(cdir / f"{i}.npy")
        c = c.reshape(c.shape[0], -1, c.shape[-1])[0, 0]   # (L,): first view = un-flipped
        codes.append(c)
        labels.append(int(np.load(ldir / f"{i}.npy").reshape(-1)[0]))
    return torch.from_numpy(np.stack(codes)).long(), torch.tensor(labels, dtype=torch.long)


# ---------------------------------------------------------------------------- model
def load_gpt(path, gpt_model, seq_len, dtype, device, ncl_infer_t):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    w = ck
    if isinstance(ck, dict):
        for key in ("model", "module", "state_dict"):
            if key in ck:
                w = ck[key]
                break
    is_ncl = any(k.startswith("noise_embed") for k in w)
    kwargs = dict(
        vocab_size=w["output.weight"].shape[0],
        block_size=seq_len,
        num_classes=w["cls_embedding.embedding_table.weight"].shape[0] - 1,  # last row = CFG "null"
        cls_token_num=1,
        model_type="c2i",
    )
    if is_ncl:
        kwargs.update(ncl=True, ncl_infer_t=ncl_infer_t)
    try:
        model = GPT_models[gpt_model](**kwargs)
    except TypeError:
        if is_ncl:
            sys.exit("This is an NCL checkpoint, but the gpt.py on PYTHONPATH has no NCL support.\n"
                     "Point PYTHONPATH at your LlamaGen_NCL folder.")
        raise
    missing, unexpected = model.load_state_dict(w, strict=False)
    missing = [k for k in missing if "freqs_cis" not in k]
    if missing or unexpected:
        sys.exit(f"Checkpoint doesn't match {gpt_model}: missing {missing[:5]} unexpected {unexpected[:5]}")
    model.to(device=device, dtype=dtype).eval()
    return model, is_ncl


def load_vq(path, vocab, device):
    """VQ decoder (for PSNR) and its L2-normalised codebook (for codebook drift)."""
    if not path or not Path(path).exists():
        return None, None
    from tokenizer.tokenizer_image.vq_model import VQ_models
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    codebook = F.normalize(sd["quantize.embedding.weight"].float(), dim=-1).to(device)
    vq = VQ_models["VQ-16"](codebook_size=vocab, codebook_embed_dim=codebook.shape[1])
    vq.load_state_dict(sd)
    return vq.to(device).eval(), codebook


def step(model, idx, cond, pos, cfg):
    """One cached forward. Returns (conditional logits, guided logits)."""
    if cfg > 1.0:
        if cond is not None:
            cond = torch.cat([cond, torch.full_like(cond, model.num_classes)])
        if idx is not None:
            idx = torch.cat([idx, idx])
    logits, _ = model(idx, cond, input_pos=pos)
    if cfg > 1.0:
        c, u = logits.chunk(2, dim=0)
        return c, u + cfg * (c - u)
    return logits, logits


def pick(logits, args, gen):
    if args.decode == "greedy":
        return logits.argmax(-1)
    logits = logits.float() / max(args.temperature, 1e-5)
    if args.top_k > 0:
        kth = torch.topk(logits, args.top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(F.softmax(logits, dim=-1), 1, generator=gen).squeeze(-1)


def token_stats(logits, target):
    """Per-position NLL, top-1 and top-5 hits. logits (B, n, V), target (B, n)."""
    logits = logits.float()
    nll = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    top5 = logits.topk(5, dim=-1).indices
    return nll, (top5[..., 0] == target).float(), (top5 == target[..., None]).any(-1).float()


# ------------------------------------------------------------------------- evaluate
@torch.no_grad()
def evaluate(model, codes, labels, args, device, vq, codebook):
    L = codes.shape[1]
    grid = int(round(math.sqrt(L)))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    acc = {k: {n: torch.zeros(L, dtype=torch.float64) for n in
               ("tf_nll", "tf_top1", "tf_top5", "ro_nll", "ro_top1", "ro_top5", "mismatch", "cbdist", "count")}
           for k in args.prefix}
    psnr = {k: [] for k in args.prefix}
    tf_all = {"nll": 0.0, "top1": 0.0, "top5": 0.0, "n": 0}
    mult = 2 if args.cfg > 1.0 else 1

    for b0 in range(0, len(codes), args.batch_size):
        x = codes[b0:b0 + args.batch_size].to(device)
        c = labels[b0:b0 + args.batch_size].to(device)
        B = x.shape[0]
        for ki, k in enumerate(args.prefix):
            with torch.device(device):
                model.setup_caches(max_batch_size=B * mult, max_seq_length=L + 1,
                                   dtype=model.tok_embeddings.weight.dtype)
            # Teacher-forced pass: class token, then true tokens 0..L-2. This also fills
            # the KV cache with the true prefix that the rollout starts from.
            c0, g0 = step(model, None, c, torch.arange(0, 1, device=device), args.cfg)
            cr, gr = step(model, x[:, :-1], None, torch.arange(1, L, device=device), args.cfg)
            tf_cond = torch.cat([c0, cr], 1)                         # tf_cond[:, j] predicts x[:, j]
            tf_nll, tf_t1, tf_t5 = token_stats(tf_cond, x)
            if ki == 0:
                tf_all["nll"] += tf_nll.sum().item()
                tf_all["top1"] += tf_t1.sum().item()
                tf_all["top5"] += tf_t5.sum().item()
                tf_all["n"] += tf_nll.numel()
            cond_j = tf_cond[:, k]
            guide_j = torch.cat([g0, gr], 1)[:, k]
            del tf_cond, cr, gr

            # Rollout: the model generates positions k..L-1 from its own tokens
            gen_tokens = x.clone()
            a = acc[k]
            for j in range(k, L):
                if j > k:   # context now contains at least one generated token
                    nll, t1, t5 = token_stats(cond_j[:, None], x[:, j:j + 1])
                    a["ro_nll"][j] += nll.sum().item()
                    a["ro_top1"][j] += t1.sum().item()
                    a["ro_top5"][j] += t5.sum().item()
                    a["tf_nll"][j] += tf_nll[:, j].sum().item()
                    a["tf_top1"][j] += tf_t1[:, j].sum().item()
                    a["tf_top5"][j] += tf_t5[:, j].sum().item()
                y = pick(guide_j, args, gen)
                gen_tokens[:, j] = y
                a["mismatch"][j] += (y != x[:, j]).float().sum().item()
                if codebook is not None:
                    a["cbdist"][j] += (1 - (codebook[y] * codebook[x[:, j]]).sum(-1)).clamp_min(0).sum().item()
                a["count"][j] += B
                if j < L - 1:
                    cl, gl = step(model, y[:, None], None, torch.tensor([j + 1], device=device), args.cfg)
                    cond_j, guide_j = cl[:, -1], gl[:, -1]

            if vq is not None and args.psnr:
                shape = [B, codebook.shape[1], grid, grid]
                fake = vq.decode_code(gen_tokens, shape).float()
                real = vq.decode_code(x, shape).float()
                row0 = math.ceil(k / grid) * (fake.shape[-2] // grid)   # first pixel row after the prefix
                if row0 < fake.shape[-2]:
                    mse = (fake[..., row0:, :] - real[..., row0:, :]).pow(2).flatten(1).mean(1)
                    psnr[k] += (10 * torch.log10(4.0 / mse.clamp_min(1e-10))).tolist()   # range [-1, 1]
        done = min(b0 + args.batch_size, len(codes))
        print(f"  {done}/{len(codes)} images", flush=True)
    return acc, psnr, tf_all


@torch.no_grad()
def benchmark(model, args, device, seq_len, num_eval_classes):
    c = torch.arange(args.bench_batch, device=device) % num_eval_classes
    kw = dict(cfg_scale=args.bench_cfg, cfg_interval=-1, temperature=1.0, top_k=0, top_p=1.0, sample_logits=True)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    generate(model, c, seq_len, **kw)          # warm-up
    sync()
    t0 = time.perf_counter()
    for _ in range(args.bench_runs):
        generate(model, c, seq_len, **kw)
    sync()
    dt = time.perf_counter() - t0
    n_img = args.bench_batch * args.bench_runs
    return n_img * seq_len / dt, 1000 * dt / n_img


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True, help="label for this model, e.g. baseline or ncl")
    ap.add_argument("--val-codes", required=True, help="folder with imagenet256_codes/ and imagenet256_labels/")
    ap.add_argument("--vq-ckpt", default="./pretrained_models/vq_ds16_c2i.pt",
                    help="VQ tokenizer, for codebook drift and PSNR (skipped if missing)")
    ap.add_argument("--gpt-model", default="GPT-B")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--prefix", default="16,64,128",
                    help="comma-separated prefix lengths in tokens (16 tokens = 1 row of the 16x16 grid)")
    ap.add_argument("--num-val", type=int, default=0, help="limit validation images (0 = all)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--decode", choices=["sample", "greedy"], default="sample")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--cfg", type=float, default=1.0, help="guidance during rollout generation (1 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ncl-infer-t", type=float, default=0.0, help="NCL models only: context noise at inference")
    ap.add_argument("--precision", choices=["auto", "fp16", "bf16", "none"], default="auto")
    ap.add_argument("--no-psnr", dest="psnr", action="store_false")
    ap.add_argument("--bench-batch", type=int, default=16)
    ap.add_argument("--bench-runs", type=int, default=3)
    ap.add_argument("--bench-cfg", type=float, default=2.0)
    ap.add_argument("--no-bench", dest="bench", action="store_false")
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/cs682/682_final_project/results")
    args = ap.parse_args(argv)
    args.prefix = sorted({int(p) for p in args.prefix.split(",")})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prec = args.precision
    if prec == "auto":
        # native bf16 needs compute capability 8.0+ (A100, L4); the T4 (7.5) gets fp16
        prec = "bf16" if device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else "fp16"
        if device.type == "cpu":
            prec = "none"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": torch.float32}[prec]
    torch.manual_seed(args.seed)

    codes, labels = load_val_codes(args.val_codes, args.image_size, args.num_val)
    L = codes.shape[1]
    if any(k < 1 or k >= L - 1 for k in args.prefix):
        sys.exit(f"--prefix values must be between 1 and {L - 2}")
    model, is_ncl = load_gpt(args.ckpt, args.gpt_model, L, dtype, device, args.ncl_infer_t)
    vq, codebook = load_vq(args.vq_ckpt, model.vocab_size, device)
    print(f"{args.name}: {'NCL' if is_ncl else 'baseline'} model, {len(codes)} val images, "
          f"precision {prec}, prefixes {args.prefix}, decode={args.decode}, cfg={args.cfg}")
    if codebook is None:
        print("  (no VQ checkpoint found: skipping codebook drift and PSNR)")

    acc, psnr, tf_all = evaluate(model, codes, labels, args, device, vq, codebook)
    tokens_per_sec = ms_per_sample = float("nan")
    if args.bench:
        print("  timing generation...")
        tokens_per_sec, ms_per_sample = benchmark(model, args, device, L, int(labels.max()) + 1)

    tf_loss = tf_all["nll"] / tf_all["n"]
    base = {
        "name": args.name, "checkpoint": args.ckpt, "ncl": is_ncl, "num_val": len(codes),
        "decode": args.decode, "temperature": args.temperature, "top_k": args.top_k, "cfg": args.cfg,
        "seed": args.seed, "precision": prec, "ncl_infer_t": args.ncl_infer_t if is_ncl else "",
        "tf_loss": tf_loss, "perplexity": math.exp(tf_loss),
        "tf_top1_acc": tf_all["top1"] / tf_all["n"], "tf_top5_acc": tf_all["top5"] / tf_all["n"],
        "tokens_per_sec": tokens_per_sec, "rollout_ms_per_sample": ms_per_sample,
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in args.prefix:
        a = {n: v.numpy() for n, v in acc[k].items()}
        cont = slice(k + 1, L)             # positions scored during the rollout
        gen_pos = slice(k, L)              # positions generated
        n_cont = a["count"][cont].sum()

        def avg(name, sl=cont, denom=n_cont):
            return float(a[name][sl].sum() / denom)

        row = dict(base, prefix=k,
                   rollout_nll=avg("ro_nll"), tf_nll_cont=avg("tf_nll"),
                   rollout_top1_acc=avg("ro_top1"), rollout_top5_acc=avg("ro_top5"),
                   tf_top1_cont=avg("tf_top1"), tf_top5_cont=avg("tf_top5"),
                   rollout_drift_mean=avg("mismatch", gen_pos, a["count"][gen_pos].sum()),
                   rollout_drift_final=float(a["mismatch"][L - 1] / a["count"][L - 1]),
                   codebook_drift_mean=avg("cbdist", gen_pos, a["count"][gen_pos].sum()) if codebook is not None else "",
                   codebook_drift_final=float(a["cbdist"][L - 1] / a["count"][L - 1]) if codebook is not None else "",
                   psnr_cont=float(np.mean(psnr[k])) if psnr[k] else "")
        row["exposure_gap_nll"] = row["rollout_nll"] - row["tf_nll_cont"]
        rows.append(row)

        with open(out / f"{args.name}_k{k}_per_position.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["position", "tf_nll", "rollout_nll", "exposure_gap", "tf_top1", "rollout_top1",
                         "mismatch", "codebook_dist"])
            for j in range(k, L):
                n = a["count"][j]
                scored = j > k
                tf_n = a["tf_nll"][j] / n if scored else ""
                ro_n = a["ro_nll"][j] / n if scored else ""
                wr.writerow([j, tf_n, ro_n, (ro_n - tf_n) if scored else "",
                             a["tf_top1"][j] / n if scored else "", a["ro_top1"][j] / n if scored else "",
                             a["mismatch"][j] / n, a["cbdist"][j] / n if codebook is not None else ""])

    cols = ["name", "prefix", "tf_loss", "perplexity", "rollout_nll", "tf_nll_cont", "exposure_gap_nll",
            "rollout_drift_mean", "rollout_drift_final", "codebook_drift_mean", "codebook_drift_final",
            "rollout_top1_acc", "rollout_top5_acc", "tf_top1_cont", "tf_top5_cont", "tf_top1_acc",
            "tf_top5_acc", "psnr_cont", "tokens_per_sec", "rollout_ms_per_sample", "ncl", "ncl_infer_t",
            "num_val", "decode", "temperature", "top_k", "cfg", "seed", "precision", "checkpoint"]
    summary = out / "eval_metrics.csv"
    new = not summary.exists()
    with open(summary, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerows(rows)
    (out / f"{args.name}_metrics.json").write_text(json.dumps(rows, indent=2))

    print(f"\n{args.name}: tf_loss {tf_loss:.4f}  perplexity {base['perplexity']:.1f}  "
          f"tokens/sec {tokens_per_sec:.0f}  ms/image {ms_per_sample:.0f}")
    for r in rows:
        print(f"  prefix {r['prefix']:>3}: rollout_nll {r['rollout_nll']:.4f}  tf_nll {r['tf_nll_cont']:.4f}  "
              f"gap {r['exposure_gap_nll']:+.4f}  top1 {r['rollout_top1_acc']:.3f}  "
              f"drift {r['rollout_drift_mean']:.3f}"
              + (f"  codebook {r['codebook_drift_mean']:.3f}" if r["codebook_drift_mean"] != "" else "")
              + (f"  psnr {r['psnr_cont']:.2f}" if r["psnr_cont"] != "" else ""))
    print(f"appended to {summary}")


if __name__ == "__main__":
    main()
