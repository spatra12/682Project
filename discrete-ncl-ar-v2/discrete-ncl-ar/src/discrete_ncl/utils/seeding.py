from __future__ import annotations

import random
from typing import Tuple
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_amp(use_amp: bool = True) -> Tuple[torch.device, bool, torch.dtype]:
    """Return (device, use_cuda, amp_dtype) tuned for Colab T4 / CUDA / CPU."""
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype = torch.float16 if (use_cuda and use_amp) else torch.float32
    return device, use_cuda, amp_dtype
