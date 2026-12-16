"""
data.py
-------
Dataset helpers.

* build_dataset(): returns an ImageNet-style dataset (ImageFolder) at a fixed resolution,
  optionally limited to a few images per class (so the project fits into a semester budget).
* SyntheticDataset: a tiny fake dataset that needs no download. It is ONLY used to
  smoke-test the code (run the whole pipeline in a minute) -- never for real results.

All images are returned as float tensors in [-1, 1] with shape (3, H, W).
"""
import random

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


class SyntheticDataset(Dataset):
    """Class-conditional fake images: a coloured disc on a coloured background."""

    def __init__(self, n=256, image_size=64, num_classes=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.num_classes = num_classes
        self.targets = torch.randint(0, num_classes, (n,), generator=g).tolist()
        base_colors = torch.rand(num_classes, 3, generator=g)
        lin = torch.linspace(-1, 1, image_size)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        images = []
        for i in range(n):
            color = base_colors[self.targets[i]]
            cx, cy = (torch.rand(2, generator=g) * 1.2 - 0.6).tolist()
            r = 0.3 + 0.3 * torch.rand(1, generator=g).item()
            mask = (((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2).float()
            img = color.view(3, 1, 1) * mask + (1 - color).view(3, 1, 1) * (1 - mask) * 0.5
            img = img + 0.03 * torch.randn(3, image_size, image_size, generator=g)
            images.append(img.clamp(0, 1) * 2 - 1)
        self.images = torch.stack(images)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.images[idx], self.targets[idx]


def build_transform(image_size, flip=False):
    tfs = [
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(image_size),
    ]
    if flip:
        tfs.append(transforms.RandomHorizontalFlip())
    tfs += [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]  # -> [-1, 1]
    return transforms.Compose(tfs)


def build_dataset(data_root, split, image_size, synthetic=False, flip=False,
                  max_per_class=None, seed=0):
    """
    data_root/split/<class_folder>/*.JPEG   (standard ImageNet / Imagenette layout)
    """
    if synthetic:
        n = 256 if split == "train" else 64
        ds = SyntheticDataset(n=n, image_size=image_size, num_classes=4,
                              seed=0 if split == "train" else 1)
        return ds

    ds = datasets.ImageFolder(f"{data_root}/{split}", transform=build_transform(image_size, flip))
    ds.num_classes = len(ds.classes)

    if max_per_class is not None:
        rng = random.Random(seed)
        per_class = {}
        for idx, t in enumerate(ds.targets):
            per_class.setdefault(t, []).append(idx)
        keep = []
        for t in sorted(per_class):
            idxs = per_class[t]
            rng.shuffle(idxs)
            keep += idxs[:max_per_class]
        keep.sort()
        sub = Subset(ds, keep)
        sub.targets = [ds.targets[i] for i in keep]
        sub.num_classes = ds.num_classes
        return sub
    return ds


def denorm(x):
    """[-1, 1] -> [0, 1]"""
    return ((x + 1) / 2).clamp(0, 1)
