#!/usr/bin/env python3
"""Part 2 CLI: Multi-noise level sweep across discrete NCL corruption rates."""

from __future__ import annotations

import argparse
from pathlib import Path
from torch.utils.data import DataLoader

from discrete_ncl.config import load_config
from discrete_ncl.utils import set_seed, resolve_device_and_amp, save_metrics_table
from discrete_ncl.data import build_image_loaders, pre_tokenize_dataset
from discrete_ncl.models import DiscreteTokenizerWrapper
from discrete_ncl.engine import ARTrainer, AREvaluator
from discrete_ncl.visualization import plot_noise_sweep_curves, plot_noise_sweep_grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Part 2: Multi-Noise Level Sweep.")
    p.add_argument("--config", type=str, default="configs/sweep.yaml")
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.dataset:
        cfg.data.dataset = args.dataset
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.output_dir:
        cfg.output_dir = args.output_dir

    set_seed(cfg.seed)
    device, use_cuda, amp_dtype = resolve_device_and_amp(cfg.training.use_amp)
    out_dir = Path(cfg.output_dir)
    real_dir = out_dir / "real_imgs"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    sample_toks, = next(iter(eval_loader))
    vis_prompts = sample_toks[:4, :cfg.evaluation.prompt_len].to(device)

    sweep_rows = []
    sweep_curves = {}
    sweep_val_curves = {}
    sweep_gen_imgs = {}

    for nl in cfg.noise_levels:
        print(f"\n--- Sweep: noise_level={nl} (strategy={cfg.ncl.strategy}) ---")
        model, hist = trainer.fit(
            train_loader, eval_loader, noise_level=nl, strategy=cfg.ncl.strategy, schedule=cfg.ncl.schedule,
            label=f"Noise-{nl}", checkpoint_dir=out_dir / "checkpoints"
        )
        sweep_val_curves[nl] = [r["val_loss"] for r in hist]

        metrics, drift_curve = evaluator.evaluate(
            model, eval_loader, real_dir, out_dir / f"imgs_noise_{nl}", noise_level=nl, strategy=cfg.ncl.strategy
        )
        metrics["model"] = f"noise={nl}"
        sweep_rows.append(metrics)
        sweep_curves[nl] = drift_curve

        gen_vis_toks, _ = model.generate_rollout(
            vis_prompts,
            target_len=cfg.data.seq_len,
            temperature=cfg.evaluation.temperature,
            top_k=cfg.evaluation.top_k,
            top_p=cfg.evaluation.top_p,
        )
        sweep_gen_imgs[nl] = tokenizer.decode_from_tokens(gen_vis_toks).cpu()

    df = save_metrics_table(sweep_rows, out_dir / "metrics_noise_sweep.csv", out_dir / "metrics_noise_sweep.json")
    plot_noise_sweep_curves(cfg.noise_levels, sweep_val_curves, sweep_rows, sweep_curves, cfg.evaluation.prompt_len, out_dir / "noise_sweep_curves.png")
    plot_noise_sweep_grid(real_dir, cfg.noise_levels, sweep_gen_imgs, out_dir / "noise_sweep_grids.png")

    print("\n--- Part 2 Noise Sweep Metrics ---")
    print(df.to_string())


if __name__ == "__main__":
    main()
