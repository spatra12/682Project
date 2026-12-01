#!/usr/bin/env python3
"""Part 1 CLI: Train & evaluate Baseline (noise=0.0) vs. Discrete NCL."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader

from discrete_ncl.config import load_config
from discrete_ncl.utils import set_seed, resolve_device_and_amp, save_metrics_table
from discrete_ncl.data import build_image_loaders, pre_tokenize_dataset
from discrete_ncl.models import DiscreteTokenizerWrapper
from discrete_ncl.engine import ARTrainer, AREvaluator
from discrete_ncl.visualization import (
    save_recon_check,
    plot_part1_summary,
    plot_step_by_step_drift,
    save_side_by_side_grid,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Part 1: Baseline vs. Discrete NCL.")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--dataset", type=str, default=None, help="Override dataset ('cifar10' or 'synthetic')")
    p.add_argument("--epochs", type=int, default=None, help="Override AR training epochs")
    p.add_argument("--noise", type=float, default=None, help="Override NCL noise level")
    p.add_argument("--strategy", type=str, default=None, help="Override NCL strategy ('uniform', 'mask', 'nearest')")
    p.add_argument("--schedule", type=str, default=None, help="Override NCL schedule")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.dataset:
        cfg.data.dataset = args.dataset
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.noise is not None:
        cfg.ncl.noise_level = args.noise
    if args.strategy:
        cfg.ncl.strategy = args.strategy
    if args.schedule:
        cfg.ncl.schedule = args.schedule
    if args.output_dir:
        cfg.output_dir = args.output_dir

    set_seed(cfg.seed)
    device, use_cuda, amp_dtype = resolve_device_and_amp(cfg.training.use_amp)
    out_dir = Path(cfg.output_dir)
    real_dir = out_dir / "real_imgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | AMP: {amp_dtype} | Output: {out_dir}")

    raw_train_loader, raw_eval_loader = build_image_loaders(cfg.data, use_cuda=use_cuda, seed=cfg.seed)

    tokenizer = DiscreteTokenizerWrapper(
        device=device,
        img_size=cfg.data.img_size,
        grid_size=cfg.data.grid_size,
        vocab_size=cfg.tokenizer.vocab_size,
        latent_dim=cfg.tokenizer.latent_dim,
        beta=cfg.tokenizer.beta,
        use_residual=cfg.tokenizer.use_residual,
        try_pretrained=cfg.tokenizer.try_pretrained,
        pretrained_repo=cfg.tokenizer.pretrained_repo,
    ).to(device)
    tokenizer.fit(raw_train_loader, epochs=cfg.tokenizer.vq_epochs, lr=cfg.tokenizer.vq_lr, weight_decay=cfg.tokenizer.vq_weight_decay)
    save_recon_check(tokenizer, raw_eval_loader, device, out_dir / "recon_check.png")

    train_tok_ds = pre_tokenize_dataset(tokenizer, raw_train_loader)
    eval_tok_ds = pre_tokenize_dataset(tokenizer, raw_eval_loader, max_save_imgs=cfg.evaluation.num_gen_samples, save_dir=real_dir)
    train_loader = DataLoader(train_tok_ds, batch_size=cfg.data.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_tok_ds, batch_size=cfg.data.batch_size, shuffle=False)

    trainer = ARTrainer(
        cfg=cfg,
        vocab_size=tokenizer.vocab_size,
        device=device,
        use_cuda=use_cuda,
        amp_dtype=amp_dtype,
        codebook_weights=tokenizer.get_codebook_weights(),
    )
    evaluator = AREvaluator(cfg=cfg, tokenizer=tokenizer, device=device, use_cuda=use_cuda)

    print("\n=== Training Baseline (noise=0.0) ===")
    model_base, hist_base = trainer.fit(
        train_loader, eval_loader, noise_level=0.0, strategy="uniform", schedule="constant",
        label="Baseline-0.0", checkpoint_dir=out_dir / "checkpoints"
    )

    print(f"\n=== Training Discrete NCL (noise={cfg.ncl.noise_level}, strategy={cfg.ncl.strategy}) ===")
    model_ncl, hist_ncl = trainer.fit(
        train_loader, eval_loader, noise_level=cfg.ncl.noise_level, strategy=cfg.ncl.strategy, schedule=cfg.ncl.schedule,
        label=f"NCL-{cfg.ncl.noise_level}", checkpoint_dir=out_dir / "checkpoints"
    )

    base_metrics, base_drift = evaluator.evaluate(model_base, eval_loader, real_dir, out_dir / "base_imgs", noise_level=0.0, strategy="uniform")
    ncl_metrics, ncl_drift = evaluator.evaluate(model_ncl, eval_loader, real_dir, out_dir / "ncl_imgs", noise_level=cfg.ncl.noise_level, strategy=cfg.ncl.strategy)
    base_metrics["model"] = "Baseline (noise=0.0)"
    ncl_metrics["model"] = f"Discrete NCL ({cfg.ncl.strategy}, noise={cfg.ncl.noise_level})"

    df = save_metrics_table([base_metrics, ncl_metrics], out_dir / "metrics_part1.csv", out_dir / "metrics_part1.json")
    hist_rows = [
        {
            "epoch": b["epoch"],
            "base_train_loss": b["train_loss"],
            "base_val_loss": b["val_loss"],
            "ncl_train_loss": n["train_loss"],
            "ncl_val_loss": n["val_loss"],
        }
        for b, n in zip(hist_base, hist_ncl)
    ]
    pd.DataFrame(hist_rows).to_csv(out_dir / "epoch_history_part1.csv", index=False)

    plot_part1_summary(hist_base, hist_ncl, base_metrics, ncl_metrics, out_dir / "comparison_summary.png")
    plot_step_by_step_drift(base_drift, ncl_drift, cfg.evaluation.prompt_len, cfg.ncl.noise_level, out_dir / "step_by_step_drift.png")
    save_side_by_side_grid(real_dir, out_dir / "base_imgs", out_dir / "ncl_imgs", cfg.ncl.noise_level, out_dir / "side_by_side_comparison.png")

    print("\n--- Part 1 Metrics ---")
    print(df.to_string())


if __name__ == "__main__":
    main()
