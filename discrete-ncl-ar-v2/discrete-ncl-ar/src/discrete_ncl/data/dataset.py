from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
import torchvision
import torchvision.transforms as transforms

from discrete_ncl.config import DataConfig


class SyntheticPatternDataset(Dataset):
    """
    Deterministic synthetic RGB image dataset with structured geometric gradients
    and shapes. Ideal for fast offline smoke tests and CI unit tests.
    """
    def __init__(self, num_samples: int = 128, img_size: int = 128, seed: int = 42):
        self.num_samples = num_samples
        self.img_size = img_size
        g = torch.Generator().manual_seed(seed)

        # Pre-generate structured color gradients + random boxes in [-1, 1]
        ys = torch.linspace(-1.0, 1.0, img_size).view(1, img_size, 1)
        xs = torch.linspace(-1.0, 1.0, img_size).view(1, 1, img_size)
        imgs = []
        labels = []
        for i in range(num_samples):
            c = torch.rand(3, 1, 1, generator=g) * 2.0 - 1.0
            grad = torch.cat([
                c[0] * xs.expand(1, img_size, img_size),
                c[1] * ys.expand(1, img_size, img_size),
                c[2] * (0.5 * (xs + ys)),
            ], dim=0)
            # Add a colored rectangle for local spatial structure
            x0 = int(torch.randint(0, max(img_size // 2, 1), (1,), generator=g).item())
            y0 = int(torch.randint(0, max(img_size // 2, 1), (1,), generator=g).item())
            w = max(img_size // 4, 4)
            h = max(img_size // 4, 4)
            box_color = torch.rand(3, 1, 1, generator=g) * 2.0 - 1.0
            grad[:, y0:y0 + h, x0:x0 + w] = box_color
            imgs.append(grad.clamp(-1.0, 1.0))
            labels.append(i % 10)
        self.imgs = torch.stack(imgs, dim=0)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.imgs[idx], int(self.labels[idx].item())


def build_image_loaders(
    data_cfg: DataConfig,
    use_cuda: bool = False,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """Build raw image DataLoaders for CIFAR-10 or SyntheticPatternDataset."""
    if data_cfg.dataset.lower() == "synthetic":
        train_ds = SyntheticPatternDataset(data_cfg.num_train_samples, data_cfg.img_size, seed=seed)
        eval_ds = SyntheticPatternDataset(data_cfg.num_eval_samples, data_cfg.img_size, seed=seed + 1)
    elif data_cfg.dataset.lower() == "cifar10":
        transform = transforms.Compose([
            transforms.Resize((data_cfg.img_size, data_cfg.img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
        full_cifar = torchvision.datasets.CIFAR10(
            root=data_cfg.data_root, train=True, download=True, transform=transform
        )
        train_end = min(data_cfg.num_train_samples, len(full_cifar))
        eval_end = min(train_end + data_cfg.num_eval_samples, len(full_cifar))
        train_ds = Subset(full_cifar, list(range(train_end)))
        eval_ds = Subset(full_cifar, list(range(train_end, eval_end)))
    else:
        raise ValueError(f"Unsupported dataset: {data_cfg.dataset}. Choose 'cifar10' or 'synthetic'.")

    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg.batch_size,
        shuffle=True,
        num_workers=data_cfg.num_workers if data_cfg.dataset.lower() != "synthetic" else 0,
        pin_memory=use_cuda,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=data_cfg.batch_size,
        shuffle=False,
        num_workers=data_cfg.num_workers if data_cfg.dataset.lower() != "synthetic" else 0,
        pin_memory=use_cuda,
    )
    return train_loader, eval_loader


@torch.no_grad()
def pre_tokenize_dataset(
    tokenizer: torch.nn.Module,
    loader: DataLoader,
    max_save_imgs: int = 0,
    save_dir: Optional[str | Path] = None,
) -> TensorDataset:
    """Encode all images in `loader` into discrete token sequences (N, seq_len)."""
    tokenizer.eval()
    all_tokens = []
    saved = 0
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    for imgs, _ in loader:
        toks = tokenizer.encode_to_tokens(imgs)
        all_tokens.append(toks.cpu())
        if save_dir is not None and saved < max_save_imgs:
            vis = (imgs.clamp(-1.0, 1.0) + 1.0) * 0.5
            for i in range(vis.size(0)):
                if saved >= max_save_imgs:
                    break
                torchvision.utils.save_image(vis[i], str(Path(save_dir) / f"real_{saved:04d}.png"))
                saved += 1

    return TensorDataset(torch.cat(all_tokens, dim=0))
