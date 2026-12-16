from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List
import yaml


@dataclass
class DataConfig:
    dataset: str = "cifar10"
    data_root: str = "./data"
    img_size: int = 128
    grid_size: int = 16
    num_train_samples: int = 2048
    num_eval_samples: int = 256
    batch_size: int = 32
    num_workers: int = 2

    @property
    def seq_len(self) -> int:
        return self.grid_size * self.grid_size


@dataclass
class TokenizerConfig:
    try_pretrained: bool = False
    pretrained_repo: str = "CompVis/ldm-vqgan-f8"
    vocab_size: int = 256
    latent_dim: int = 128
    beta: float = 0.25
    use_residual: bool = True
    vq_epochs: int = 6
    vq_lr: float = 1e-3
    vq_weight_decay: float = 1e-4


@dataclass
class ModelConfig:
    embed_dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    ffn_mult: int = 4
    dropout: float = 0.1
    tie_weights: bool = False


@dataclass
class NCLConfig:
    noise_level: float = 0.15
    strategy: str = "uniform"   # "uniform" | "mask" | "nearest"
    schedule: str = "constant"  # "constant" | "linear_warmup" | "cosine_decay"


@dataclass
class TrainingConfig:
    epochs: int = 8
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_epochs: int = 1
    grad_clip: float = 1.0
    use_amp: bool = True


@dataclass
class EvalConfig:
    prompt_len: int = 32
    num_eval_batches: int = 4
    num_gen_samples: int = 64
    temperature: float = 0.85
    top_k: int = 25
    top_p: float = 0.95


@dataclass
class ExperimentConfig:
    seed: int = 42
    output_dir: str = "./outputs/part1_baseline_vs_ncl"
    noise_levels: List[float] = field(default_factory=lambda: [0.0, 0.05, 0.15, 0.30])
    strategies: List[str] = field(default_factory=lambda: ["uniform"])
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ncl: NCLConfig = field(default_factory=NCLConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _update_dataclass(dc_instance: Any, updates: Dict[str, Any]) -> Any:
    for k, v in updates.items():
        if hasattr(dc_instance, k):
            setattr(dc_instance, k, v)
    return dc_instance


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = ExperimentConfig()
    for top_key in ["seed", "output_dir", "noise_levels", "strategies"]:
        if top_key in raw:
            setattr(cfg, top_key, raw[top_key])

    if "data" in raw:
        _update_dataclass(cfg.data, raw["data"])
    if "tokenizer" in raw:
        _update_dataclass(cfg.tokenizer, raw["tokenizer"])
    if "model" in raw:
        _update_dataclass(cfg.model, raw["model"])
    if "ncl" in raw:
        _update_dataclass(cfg.ncl, raw["ncl"])
    if "training" in raw:
        _update_dataclass(cfg.training, raw["training"])
    if "evaluation" in raw:
        _update_dataclass(cfg.evaluation, raw["evaluation"])
    return cfg
