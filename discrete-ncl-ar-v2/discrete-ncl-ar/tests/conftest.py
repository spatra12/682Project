import pytest
import torch

from discrete_ncl.config import ExperimentConfig


@pytest.fixture
def tiny_cfg(tmp_path) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.seed = 123
    cfg.output_dir = str(tmp_path / "outputs")
    cfg.data.dataset = "synthetic"
    cfg.data.img_size = 32
    cfg.data.grid_size = 4          # 32 / 8 = 4 -> seq_len = 16
    cfg.data.num_train_samples = 16
    cfg.data.num_eval_samples = 8
    cfg.data.batch_size = 4
    cfg.data.num_workers = 0
    cfg.tokenizer.vocab_size = 16
    cfg.tokenizer.latent_dim = 16
    cfg.tokenizer.vq_epochs = 1
    cfg.model.embed_dim = 32
    cfg.model.num_heads = 4
    cfg.model.num_layers = 2
    cfg.training.epochs = 1
    cfg.training.use_amp = False
    cfg.evaluation.prompt_len = 4
    cfg.evaluation.num_eval_batches = 2
    cfg.evaluation.num_gen_samples = 4
    cfg.evaluation.top_k = 5
    return cfg


@pytest.fixture
def cpu_device() -> torch.device:
    return torch.device("cpu")
