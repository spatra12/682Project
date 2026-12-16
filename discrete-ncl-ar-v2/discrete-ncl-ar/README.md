# Discrete Next-Token Autoregressive Visual Generation with Noisy Context Learning (NCL)

A modular PyTorch research codebase investigating **Exposure Bias** and **Autoregressive Rollout Drift** in discrete next-token image generation (`TokenAR`) using **Discrete Noisy Context Learning (NCL)**.

---

## Architecture Overview

```
Raw Images (128x128)
   │
   ▼
DiscreteTokenizerWrapper (Pretrained VQModel or FastDiscreteVQVAE w/ Residual Blocks)
   │  └─ 16x16 discrete codebook grid (N = 256 tokens, raster-ordered)
   ▼
DiscreteNoisyContextCorruptor (Training-Only NCL)
   │  ├─ uniform : random vocabulary token swap
   │  ├─ mask    : dedicated [MASK] token corruption
   │  └─ nearest : L2 codebook-neighbor semantic swap
   │  └─ Schedules: constant | linear_warmup | cosine_decay
   ▼
DiscreteCausalAR (Pre-Norm Causal Transformer + Cross-Entropy Loss)
   │  └─ Inference: Top-k + Top-p (Nucleus) Autoregressive Rollout
   ▼
VQ-VAE Decoder  ──►  Generated Images + Multi-Metric Evaluation Suite
```

---

## Repository Structure

```text
discrete-ncl-ar/
├── configs/
│   ├── default.yaml               # Part 1: Baseline (0.0) vs. Discrete NCL (0.15)
│   └── sweep.yaml                 # Part 2: Multi-noise sweep (0.0 -> 0.30)
├── scripts/
│   ├── run_experiment.py          # CLI for Part 1 comparison
│   ├── run_noise_sweep.py         # CLI for Part 2 sweep
│   └── run_all.py                 # Full pipeline + ZIP archiving
├── src/discrete_ncl/
│   ├── config.py                  # Typed YAML/dataclass configuration
│   ├── data/dataset.py            # CIFAR-10 & SyntheticPatternDataset + pre-tokenization
│   ├── models/
│   │   ├── vqvae.py               # FastDiscreteVQVAE (ResBlocks + perplexity/utilization) & wrapper
│   │   ├── corruption.py          # Discrete NCL strategies & curriculum schedules
│   │   └── transformer_ar.py      # Pre-Norm Causal AR Transformer + Top-k/Top-p rollout
│   ├── engine/
│   │   ├── trainer.py             # AMP, cosine warmup LR, grad clipping, checkpointing
│   │   └── evaluator.py           # TF loss, PPL, exposure gap, drift curves, Top-1/5, FID/Approx-FD
│   ├── visualization/plots.py     # Recon check, loss curves, drift curves, visual comparison grids
│   └── utils/                     # Reproducibility seeding & JSON/CSV logging
├── tests/                         # Pytest unit & end-to-end smoke test suite
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Run the Test Suite
```bash
pytest
```

### 3. Run Experiments

**Fast offline smoke test (Synthetic dataset, CPU/GPU):**
```bash
python scripts/run_experiment.py --config configs/default.yaml --dataset synthetic --epochs 2
```

**Part 1: Baseline vs. Discrete NCL on CIFAR-10 (Colab T4 tuned):**
```bash
python scripts/run_experiment.py --config configs/default.yaml --strategy nearest --schedule cosine_decay
```

**Part 2: Multi-Noise Level Sweep (`0.0, 0.05, 0.15, 0.30`):**
```bash
python scripts/run_noise_sweep.py --config configs/sweep.yaml
```

**Full End-to-End Run + ZIP Archive:**
```bash
python scripts/run_all.py
```

---

## Evaluation Metrics Logged

| Metric | Description |
| :--- | :--- |
| `tf_loss` / `perplexity` | Teacher-forced Cross-Entropy loss and token perplexity ($\exp(\mathcal{L})$) |
| `rollout_nll` / `exposure_gap_nll` | Autoregressive rollout NLL and Exposure Gap ($\mathcal{L}_{	ext{rollout}} - \mathcal{L}_{	ext{TF}}$) |
| `rollout_drift_mean` / `final` | Mean and final-step token mismatch rate across continuation steps |
| `rollout_top1_acc` / `top5_acc` | Top-1 and Top-5 token prediction accuracy during self-conditioned rollout |
| `tokens_per_sec` / `rollout_ms_per_sample` | Autoregressive inference throughput and per-sample latency |
| `Clean-FID` / `Approx-FD` | Distribution fidelity (Clean-FID when installed, deterministic pixel Fréchet fallback otherwise) |
