import torch
from pathlib import Path
from torch.utils.data import DataLoader

from discrete_ncl.data import build_image_loaders, pre_tokenize_dataset
from discrete_ncl.models import DiscreteTokenizerWrapper
from discrete_ncl.engine import ARTrainer, AREvaluator
from discrete_ncl.visualization import save_recon_check, plot_part1_summary, plot_step_by_step_drift, save_side_by_side_grid
from discrete_ncl.utils import set_seed


def test_end_to_end_smoke_pipeline(tiny_cfg, cpu_device):
    set_seed(tiny_cfg.seed)
    out_dir = Path(tiny_cfg.output_dir)
    real_dir = out_dir / "real_imgs"

    raw_train, raw_eval = build_image_loaders(tiny_cfg.data, use_cuda=False, seed=tiny_cfg.seed)
    tok = DiscreteTokenizerWrapper(
        device=cpu_device,
        img_size=tiny_cfg.data.img_size,
        grid_size=tiny_cfg.data.grid_size,
        vocab_size=tiny_cfg.tokenizer.vocab_size,
        latent_dim=tiny_cfg.tokenizer.latent_dim,
        try_pretrained=False,
    )
    vq_hist = tok.fit(raw_train, epochs=1)
    assert len(vq_hist) == 1
    recon_path = save_recon_check(tok, raw_eval, cpu_device, out_dir / "recon_check.png", n_imgs=4)
    assert recon_path.exists()

    train_ds = pre_tokenize_dataset(tok, raw_train)
    eval_ds = pre_tokenize_dataset(tok, raw_eval, max_save_imgs=4, save_dir=real_dir)
    train_loader = DataLoader(train_ds, batch_size=tiny_cfg.data.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=tiny_cfg.data.batch_size, shuffle=False)

    trainer = ARTrainer(
        cfg=tiny_cfg,
        vocab_size=tok.vocab_size,
        device=cpu_device,
        use_cuda=False,
        amp_dtype=torch.float32,
        codebook_weights=tok.get_codebook_weights(),
    )
    evaluator = AREvaluator(cfg=tiny_cfg, tokenizer=tok, device=cpu_device, use_cuda=False)

    m_base, h_base = trainer.fit(train_loader, eval_loader, noise_level=0.0, strategy="uniform", epochs=1, label="base")
    m_ncl, h_ncl = trainer.fit(train_loader, eval_loader, noise_level=0.2, strategy="nearest", epochs=1, label="ncl")

    bm, bd = evaluator.evaluate(m_base, eval_loader, real_dir, out_dir / "base_imgs", noise_level=0.0)
    nm, nd = evaluator.evaluate(m_ncl, eval_loader, real_dir, out_dir / "ncl_imgs", noise_level=0.2, strategy="nearest")

    for metrics in (bm, nm):
        for key in [
            "tf_loss", "perplexity", "rollout_nll", "exposure_gap_nll",
            "rollout_drift_mean", "rollout_top1_acc", "rollout_top5_acc", "tokens_per_sec",
        ]:
            assert key in metrics

    p1 = plot_part1_summary(h_base, h_ncl, bm, nm, out_dir / "summary.png")
    p2 = plot_step_by_step_drift(bd, nd, tiny_cfg.evaluation.prompt_len, 0.2, out_dir / "drift.png", ma_window=4)
    p3 = save_side_by_side_grid(real_dir, out_dir / "base_imgs", out_dir / "ncl_imgs", 0.2, out_dir / "grid.png", n_rows=2)
    assert p1.exists() and p2.exists() and p3.exists()
