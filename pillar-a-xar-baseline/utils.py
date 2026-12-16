"""utils.py -- small shared helpers (seeding, timing, image grids, parameter counts)."""
import os
import random
import time

import numpy as np
import torch
from torchvision.utils import save_image


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync(device):
    """Wait for the GPU to finish (needed for honest timing)."""
    if device.type == "cuda":
        torch.cuda.synchronize()


class Timer:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        sync(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *args):
        sync(self.device)
        self.elapsed = time.perf_counter() - self.t0


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_grid(images_01, path, nrow=8):
    """images_01: (B,3,H,W) in [0,1]"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_image(images_01, path, nrow=nrow, padding=2)


def lr_at(step, total_steps, base_lr, warmup_steps, min_ratio=0.1):
    """Linear warm-up followed by cosine decay down to min_ratio * base_lr."""
    import math
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1 - min_ratio) * cosine)
