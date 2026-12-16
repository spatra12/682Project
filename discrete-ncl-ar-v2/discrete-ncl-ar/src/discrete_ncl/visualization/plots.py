from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import torchvision


@torch.no_grad()
def save_recon_check(
    tokenizer: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_path: str | Path,
    n_imgs: int = 6,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs, _ = next(iter(loader))
    imgs = imgs[:n_imgs].to(device)
    toks = tokenizer.encode_to_tokens(imgs)
    recon = tokenizer.decode_from_tokens(toks)
    real_vis = (imgs.clamp(-1.0, 1.0) + 1.0) * 0.5
    grid = torch.cat([real_vis, recon], dim=0)
    torchvision.utils.save_image(grid, str(out_path), nrow=min(n_imgs, imgs.size(0)))
    return out_path


def plot_part1_summary(
    hist_base: List[Dict[str, float]],
    hist_ncl: List[Dict[str, float]],
    base_metrics: Dict[str, float],
    ncl_metrics: Dict[str, float],
    out_path: str | Path,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep_x = [r["epoch"] for r in hist_base]

    axes[0].plot(ep_x, [r["train_loss"] for r in hist_base], label="Base Train")
    axes[0].plot(ep_x, [r["train_loss"] for r in hist_ncl], label="NCL Train")
    axes[0].plot(ep_x, [r["val_loss"] for r in hist_base], "--", label="Base Val")
    axes[0].plot(ep_x, [r["val_loss"] for r in hist_ncl], "--", label="NCL Val")
    axes[0].set_title("Discrete Next-Token Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    m_keys = ["rollout_drift_mean", "rollout_top5_acc"]
    x_idx = np.arange(len(m_keys))
    w = 0.35
    axes[1].bar(x_idx - w / 2, [base_metrics[k] for k in m_keys], width=w, label="Baseline")
    axes[1].bar(x_idx + w / 2, [ncl_metrics[k] for k in m_keys], width=w, label="Discrete NCL")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(["Mean Drift (lower=better)", "Top-5 Acc (higher=better)"])
    axes[1].set_title("Exposure Bias / Rollout Behavior")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_step_by_step_drift(
    base_curve: np.ndarray,
    ncl_curve: np.ndarray,
    prompt_len: int,
    ncl_noise: float,
    out_path: str | Path,
    ma_window: int = 16,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps_x = np.arange(prompt_len + 1, prompt_len + 1 + len(base_curve))

    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.plot(steps_x, base_curve, label="Baseline (noise=0.0)", alpha=0.55)
    ax.plot(steps_x, ncl_curve, label=f"Discrete NCL (noise={ncl_noise})", alpha=0.55)

    if len(base_curve) >= ma_window:
        kernel = np.ones(ma_window) / ma_window
        sm_b = np.convolve(base_curve, kernel, mode="valid")
        sm_n = np.convolve(ncl_curve, kernel, mode="valid")
        ax.plot(steps_x[ma_window - 1:], sm_b, "--", linewidth=2, label=f"Baseline ({ma_window}-step MA)")
        ax.plot(steps_x[ma_window - 1:], sm_n, "--", linewidth=2, label=f"NCL ({ma_window}-step MA)")

    ax.set_title("Step-by-Step Rollout Drift Across Token Positions")
    ax.set_xlabel("Token Position in Sequence")
    ax.set_ylabel("Mismatch / Drift Rate")
    ax.legend()
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def save_side_by_side_grid(
    real_dir: str | Path,
    base_dir: str | Path,
    ncl_dir: str | Path,
    ncl_noise: float,
    out_path: str | Path,
    n_rows: int = 6,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    real_files = sorted([f for f in os.listdir(real_dir) if f.endswith(".png")])[:n_rows]
    base_files = sorted([f for f in os.listdir(base_dir) if f.endswith(".png")])[:n_rows]
    ncl_files = sorted([f for f in os.listdir(ncl_dir) if f.endswith(".png")])[:n_rows]
    actual_rows = min(len(real_files), len(base_files), len(ncl_files))

    fig, axes = plt.subplots(actual_rows, 3, figsize=(7.5, 2.3 * actual_rows))
    cols = ["Ground Truth", "Baseline (noise=0.0)", f"Discrete NCL (noise={ncl_noise})"]

    for r in range(actual_rows):
        imgs = [
            Image.open(os.path.join(real_dir, real_files[r])).convert("RGB"),
            Image.open(os.path.join(base_dir, base_files[r])).convert("RGB"),
            Image.open(os.path.join(ncl_dir, ncl_files[r])).convert("RGB"),
        ]
        for c, im in enumerate(imgs):
            ax = axes[r, c] if actual_rows > 1 else axes[c]
            ax.imshow(im)
            ax.axis("off")
            if r == 0:
                ax.set_title(cols[c], fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_noise_sweep_curves(
    noise_levels: List[float],
    val_curves: Dict[float, List[float]],
    sweep_rows: List[Dict[str, float]],
    drift_curves: Dict[float, np.ndarray],
    prompt_len: int,
    out_path: str | Path,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for nl in noise_levels:
        ep_s = range(1, len(val_curves[nl]) + 1)
        axes[0].plot(ep_s, val_curves[nl], marker="o", markersize=3, label=f"noise={nl}")
    axes[0].set_title("Validation Loss Across Noise Levels")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("TF Val Loss")
    axes[0].legend()

    axes[1].plot(
        [r["noise_level"] for r in sweep_rows],
        [r["rollout_drift_mean"] for r in sweep_rows],
        marker="s",
        label="Mean Rollout Drift",
    )
    axes[1].plot(
        [r["noise_level"] for r in sweep_rows],
        [r["rollout_top5_acc"] for r in sweep_rows],
        marker="^",
        label="Rollout Top-5 Acc",
    )
    axes[1].set_title("Drift & Top-5 Acc vs. NCL Noise")
    axes[1].set_xlabel("NCL Noise Level")
    axes[1].legend()

    win = 16
    for nl in noise_levels:
        curve = drift_curves[nl]
        steps_x = np.arange(prompt_len + 1, prompt_len + 1 + len(curve))
        if len(curve) >= win:
            sm = np.convolve(curve, np.ones(win) / win, mode="valid")
            axes[2].plot(steps_x[win - 1:], sm, label=f"noise={nl}")
        else:
            axes[2].plot(steps_x, curve, label=f"noise={nl}")
    axes[2].set_title("Smoothed Step-by-Step Drift")
    axes[2].set_xlabel("Token Position")
    axes[2].set_ylabel("Drift Rate")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def plot_noise_sweep_grid(
    real_dir: str | Path,
    noise_levels: List[float],
    sweep_gen_imgs: Dict[float, torch.Tensor],
    out_path: str | Path,
    n_rows: int = 4,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    real_files = sorted([f for f in os.listdir(real_dir) if f.endswith(".png")])[:n_rows]
    actual_rows = len(real_files)
    n_cols = 1 + len(noise_levels)

    fig, axes = plt.subplots(actual_rows, n_cols, figsize=(2.2 * n_cols, 2.1 * actual_rows))
    headers = ["Ground Truth"] + [f"noise={nl}" for nl in noise_levels]

    for r in range(actual_rows):
        real_im = Image.open(os.path.join(real_dir, real_files[r])).convert("RGB")
        ax0 = axes[r, 0] if actual_rows > 1 else axes[0]
        ax0.imshow(real_im)
        ax0.axis("off")
        if r == 0:
            ax0.set_title(headers[0], fontsize=9, fontweight="bold")

        for c_idx, nl in enumerate(noise_levels, start=1):
            im_arr = sweep_gen_imgs[nl][r].permute(1, 2, 0).numpy()
            ax = axes[r, c_idx] if actual_rows > 1 else axes[c_idx]
            ax.imshow(np.clip(im_arr, 0.0, 1.0))
            ax.axis("off")
            if r == 0:
                ax.set_title(headers[c_idx], fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path
