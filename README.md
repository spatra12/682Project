# Mitigating Exposure Bias in Autoregressive Visual Generation
### A Comparative Study of Next-Token, Next-X, and Discrete NCL Prediction

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Branch](https://img.shields.io/badge/Branch-ncl__discrete__autoregression-881c1c.svg)](#branch-overview-ncl_discrete_autoregression)
[![Course](https://img.shields.io/badge/UMass%20Amherst-COMPSCI%20682-0f172a.svg)](#authors--contributions)

---

## 1. Project Overview & Motivation

Autoregressive (AR) sequence modeling has transformed natural language processing through simple next-token cross-entropy objectives and predictable scaling laws. However, transferring AR generation directly to natural images runs into two coupled bottlenecks:

1. **Sequential Decoding Latency:** Images contain dense 2D spatial redundancy. Flattening a latent feature map into a 1D raster sequence of discrete codebook indices forces the generator to run hundreds of sequential forward passes per image.
2. **Exposure Bias:** Standard AR models train under *teacher forcing*, conditioning every prediction step on ground-truth history $x_{<t}$. At inference time, the model must condition on its own previously sampled predictions $\hat{x}_{<t}$. Minor early mistakes compound across long rollouts, causing structural drift and visual blur.

Recent work tackles these bottlenecks from two distinct angles:
* **xAR (Ren et al., 2025)** generalizes discrete next-token classification into continuous **Next-X** entity prediction (grouping neighboring patches into $2\times2$ or $4\times4$ cells predicted via flow matching) and introduces **Noisy Context Learning (NCL)** to corrupt conditioning history during training.
* **LlamaGen (Sun et al., 2024)** demonstrates that standard discrete next-token AR can remain competitive with diffusion models when paired with a strong VQ tokenizer and modern LLaMA decoder blocks (RMSNorm, SwiGLU, 2D RoPE, and KV-caching).

Because xAR simultaneously changes prediction granularity (tokens vs. cells), output parameterization (discrete cross-entropy vs. continuous flow matching), and training context (clean vs. noisy), it is difficult to tell which mechanism drives the observed gains. This **COMPSCI 682 (Neural Networks)** research project at **UMass Amherst** isolates these factors through a controlled, three-pillar empirical study.

### Core Research Questions
* **RQ1 (Granularity vs. Efficiency):** How do generation quality (FID) and per-image sampling latency trade off between single-token discrete AR and continuous multi-patch Next-X cell prediction?
* **RQ2 (Isolated Impact of NCL on Discrete AR):** Does retrofitting NCL—either via *in-vocabulary discrete token corruption* or *continuous embedding-space Gaussian noise*—reduce rollout drift and improve fidelity without degrading clean likelihood or test-time speed?
* **RQ3 (Exposure Gap Dynamics):** How does divergence between teacher-forced and free-running rollouts evolve across sequence positions in discrete classification, continuous flow/regression heads, and scaled LlamaGen architectures?

---

## 2. Dataset & Key Design Choices

### Dataset: Imagenette-160
Our project evaluates models on **Imagenette-160**, a standardized 10-class subset of ImageNet (ILSVRC-2012) containing **13,394 natural RGB images** (**9,469 training** / **3,925 validation**) across 10 object categories (*tench, English springer, cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute*).
* **Preprocessing:** All images are resized to $128\times128$ and channel-wise normalized to $[-1, 1]$ (mean `0.5`, std `0.5`).
* **Compute-Constrained Ablation Protocol:** The xAR baseline suite and LlamaGen-B runs use the official Imagenette-160 splits. For rapid multi-noise sweeps on a single 15 GB NVIDIA T4 GPU (Colab), the Discrete TokenAR + NCL branch uses a deterministic, non-overlapping subset (**2,048 train / 256 eval**, saving 64 reference images for pixel-space `Approx-FD`), plus an offline `SyntheticPatternDataset` for unit tests and CI smoke checks.

### Why Downsample to a $16\times16$ Latent Grid ($N = 256$ Tokens)?
Every $128\times128$ image is compressed by an $8\times$ spatial tokenizer into a **$16\times16$ grid (256 tokens)** for three reasons:
1. **Quadratic Attention Scaling:** Causal self-attention scales as $\mathcal{O}(L \cdot N^2 d)$. Modeling raw $128\times128$ pixels ($N=16{,}384$) is intractable on a single GPU, and even a $32\times32$ grid ($N=1{,}024$) requires $16\times$ more attention FLOPs and $4\times$ longer sequential rollouts than $16\times16$.
2. **Clean Power-of-Two Divisibility for Next-X Cells:** A $16\times16$ grid partitions evenly into non-overlapping Next-X cells of width $c \in \{1, 2, 4\}$ without padding:
   $$M(c) = \frac{16}{c} \times \frac{16}{c} = \frac{256}{c^2} \quad \Longrightarrow \quad M(1)=256,\; M(2)=64,\; M(4)=16$$
3. **Alignment with SOTA Visual AR:** Standardizing on $16\times16$ matches VQGAN, LlamaGen, and xAR benchmarks while fitting cleanly within 15 GB VRAM.

---

## 3. The Three Experimental Pillars

| Pillar | Model Family | Representation & Objective | NCL Mechanism |
| :--- | :--- | :--- | :--- |
| **Pillar A: xAR Baseline Suite** | `token`, `token_ncl`, `nextx_c1`, `nextx_c2`, `nextx_c2_ncl`, `nextx_c2_regress`, `nextx_c4` | Discrete tokens (CE) vs. continuous cells $c \in \{1,2,4\}$ (Flow-Matching & MSE) | Continuous Gaussian context noise (`nextx_c2_ncl`) & discrete baseline noise (`token_ncl`) |
| **Pillar B: Discrete TokenAR + NCL** *(this branch)* | `FastDiscreteVQVAE` + 4-Layer `DiscreteCausalAR` | $16\times16$ discrete codebook IDs ($V=256$), Cross-Entropy | In-vocabulary discrete token swaps (`uniform`, `[MASK]`, $L_2$ `nearest`), $p \in [0.00, 0.30]$ |
| **Pillar C: Scaled LlamaGen-B + NCL** | Pretrained VQ Tokenizer + `LlamaGen-B` (RMSNorm, SwiGLU, 2D RoPE, KV-Cache) | Discrete codebook IDs, Cross-Entropy | Continuous xAR-style Gaussian interpolation $F = (1-t)X + t\epsilon$ on token embeddings |

---

## 4. Branch Overview: `ncl_discrete_autoregression`

This branch (`ncl_discrete_autoregression`) contains the complete, modular PyTorch codebase for **Pillar B**: Stage-1 VQ-VAE discrete tokenization, Stage-2 causal Transformer training with Discrete NCL, multi-metric rollout evaluation, plotting, and unit tests.

```bash
git checkout ncl_discrete_autoregression
