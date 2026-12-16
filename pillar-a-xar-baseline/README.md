# Mitigating Exposure Bias in Autoregressive Visual Generation

### A Comparative Study of Next-Token, Next-X, and Noisy Context Learning (NCL)

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
![Course](https://img.shields.io/badge/UMass%20Amherst-COMPSCI%20682-0f172a.svg)
![Pillar](https://img.shields.io/badge/Pillar-A%3A%20xAR%20Baseline%20Suite-881c1c.svg)

---

## 1. Project Overview & Motivation

Autoregressive (AR) models generate sequences by predicting the next element conditioned on previously generated elements. Although this approach has achieved significant success in natural language processing, applying it to visual generation introduces two important challenges:

1. **Sequential Generation Latency:** Images contain spatially structured information. Flattening a two-dimensional latent representation into a sequence of discrete tokens requires many sequential prediction steps.
2. **Exposure Bias:** During training, models typically use teacher forcing and condition predictions on ground-truth previous tokens. During inference, however, they condition on their own predictions. Early mistakes can accumulate and cause increasingly inaccurate predictions over longer generation sequences.

This project investigates alternative autoregressive prediction strategies to understand their effects on generation quality, computational efficiency, and exposure bias.

This repository implements **Pillar A: the xAR Baseline Suite** of a broader COMPSCI 682 research project at the University of Massachusetts Amherst.

The implementation compares conventional discrete next-token prediction with continuous Next-X cell prediction and investigates whether Noisy Context Learning (NCL) improves robustness to imperfect conditioning histories.

### Research Questions

- **RQ1 – Prediction Granularity vs. Efficiency:** How does predicting multiple latent positions per step affect generation quality and sampling latency compared with conventional next-token prediction?
- **RQ2 – Impact of Noisy Context Learning:** Does corrupting the conditioning context during training improve robustness and reduce exposure bias?
- **RQ3 – Exposure Gap Dynamics:** How does the divergence between teacher-forced and free-running model representations evolve across generation steps? How do continuous flow-matching and regression-based prediction compare?

---

## 2. Dataset & Representation

### Dataset: Imagenette-160

The full experimental pipeline is designed to use **Imagenette-160**, a 10-class subset of ImageNet.

The dataset contains 13,394 images:

- Training: 9,469 images
- Validation: 3,925 images
- Image resolution: 128 × 128 pixels

Images are resized and normalized before being passed to the VQ-VAE tokenizer.

### VQ-VAE Representation

A VQ-VAE tokenizer converts each input image into a 16 × 16 latent grid.

This produces:

- 256 discrete codebook indices per image.
- A corresponding sequence of continuous codebook embeddings.

Both prediction families use the same tokenizer representation, allowing their generation strategies to be compared under a shared visual encoding.

### Why a 16 × 16 Latent Grid?

The 16 × 16 representation provides a practical compromise between computational cost and spatial information.

It also supports different prediction granularities without requiring padding:

| Cell size | Predictions per image | Prediction strategy |
|---|---:|---|
| 1 × 1 | 256 | Individual latent positions |
| 2 × 2 | 64 | Groups of four latent positions |
| 4 × 4 | 16 | Groups of sixteen latent positions |

For a grid with spatial dimension 16 and cell size \(c\), the number of autoregressive prediction steps is:

\[
M(c) = \frac{16}{c}\times\frac{16}{c}
      = \frac{256}{c^2}
\]

Larger cells reduce the number of sequential prediction steps, potentially improving sampling efficiency.

---

## 3. Experimental Configurations

The repository implements seven experimental configurations.

| Experiment | Model | Configuration | Research objective |
|---|---|---|---|
| `token` | TokenAR | Discrete next-token prediction | Baseline |
| `token_ncl` | TokenAR | Discrete prediction with NCL | RQ2 |
| `nextx_c1` | NextXAR | Next-X, cell size 1 | RQ1 |
| `nextx_c2` | NextXAR | Next-X, cell size 2 | RQ1 |
| `nextx_c2_ncl` | NextXAR | Next-X, cell size 2, with NCL | RQ2 |
| `nextx_c2_regress` | NextXAR | Cell size 2 with regression head | RQ3 |
| `nextx_c4` | NextXAR | Next-X, cell size 4 | RQ1 |

### 3.1 Discrete Next-Token Prediction

The conventional autoregressive baseline predicts one discrete codebook index at a time.

- Representation: discrete VQ-VAE indices.
- Prediction objective: categorical cross-entropy.
- Sequence length: 256 predictions per image.

This configuration provides the reference point for evaluating alternative prediction strategies.

### 3.2 Continuous Next-X Prediction

Next-X predicts groups of neighboring latent positions rather than individual discrete tokens.

The model uses a causal Transformer to produce conditioning features for each cell. A prediction head then estimates the continuous latent representation of the next cell.

Two prediction approaches are implemented:

- **Flow Matching:** Learns a conditional velocity field and generates continuous representations through iterative Euler sampling.
- **Regression:** Directly predicts the target representation using a mean squared error objective.

The cell-size experiments investigate the relationship between prediction granularity and sequential generation cost.

### 3.3 Noisy Context Learning (NCL)

NCL introduces noise into the conditioning context during training while keeping the prediction target clean.

This encourages the model to make predictions even when its previous context is imperfect.

The implementation supports two context representations:

**Continuous context noise**

\[
x_{\text{noisy}} = (1-s)x+s\epsilon
\]

where:

- \(x\) is the original context embedding.
- \(\epsilon\) is Gaussian noise.
- \(s\) is sampled from a bounded noise interval.

**Discrete context noise**

Discrete token experiments support:

- Gaussian noise applied to token embeddings (`embed`).
- Random token replacement (`replace`).

NCL is applied probabilistically during training. The default configuration uses a 50% probability of applying noise.

---

## 4. Repository Structure & Pipeline

The implementation is organized into modular scripts.

| File | Responsibility |
|---|---|
| `train_vqvae.py` | Train the VQ-VAE image tokenizer |
| `extract_features.py` | Extract discrete tokens and continuous embeddings |
| `train_ar.py` | Train autoregressive models and experiment configurations |
| `evaluate.py` | Evaluate generation quality and sampling performance |
| `exposure_gap.py` | Measure step-wise exposure gap |
| `plot_results.py` | Generate result plots and comparison tables |
| `sample.py` | Generate image samples for qualitative evaluation |
| `models.py` | Implement TokenAR, NextXAR, NCL, and prediction heads |
| `vqvae.py` | VQ-VAE architecture and tokenizer components |
| `data.py` | Dataset loading and preprocessing |
| `utils.py` | Shared utilities and helper functions |
| `run_all.sh` | Bash experiment orchestration |
| `run_all.ps1` | PowerShell experiment orchestration |

### Pipeline Overview

The complete experimental pipeline consists of five main stages:

1. **Tokenizer Training:** Train a VQ-VAE to encode images into a 16 × 16 latent representation.
2. **Feature Extraction:** Encode the dataset and cache discrete tokens and continuous embeddings.
3. **Autoregressive Training:** Train the seven experimental configurations.
4. **Evaluation:** Measure generation quality, inference latency, and exposure gap.
5. **Visualization:** Generate plots, sample grids, and result summaries.

---

## 5. Installation & Execution

### Requirements

- Python 3.x
- PyTorch
- Dependencies listed in `requirements.txt`
- A CUDA-capable GPU is recommended for full experiments.

### Installation

```bash
pip install -r requirements.txt
```

### CPU Smoke Test

A lightweight smoke test is available to verify that the pipeline executes successfully.

**Windows PowerShell:**

```powershell
.\run_all.ps1 smoke
```

**Linux / macOS:**

```bash
bash run_all.sh smoke
```

The smoke test uses synthetic data and reduced training settings. It checks the execution of the tokenizer, feature extraction, all seven model configurations, evaluation, and plotting stages.

A successful smoke test verifies pipeline execution; it does not establish final model performance or scientific conclusions.

### Full Experiments

**Windows PowerShell:**

```powershell
.\run_all.ps1
```

**Linux / macOS:**

```bash
bash run_all.sh
```

The full pipeline uses Imagenette-160 and requires substantially more computational resources. A CUDA-capable GPU is recommended.

The scripts handle the experiment stages and save outputs under the configured runs directory.

---

## 6. Evaluation Methodology

The implementation evaluates models using complementary metrics.

### Generation Quality

- **FID (Fréchet Inception Distance):** Measures the similarity between generated and real image distributions.
- **Inception Score (IS):** Evaluates image quality and class diversity.

### Computational Efficiency

- **Sampling Latency:** Measures the time required by the autoregressive sampling loop.

Next-X reduces the number of Transformer prediction steps by grouping multiple latent positions into cells. Flow-matching sampling introduces additional prediction-head evaluations within each cell.

Latency comparisons should therefore consider both the number of autoregressive steps and the cost of continuous sampling.

### Exposure Gap

The exposure-gap analysis compares model representations under teacher-forced and free-running contexts.

At each prediction position \(i\), the implementation measures the divergence between the corresponding hidden representations:

\[
\Delta_i =
\left\|
F(X^{<i})-F(X^{*<i})
\right\|^2
\]

where \(F\) denotes the model's hidden representation under the corresponding context.

Because real and generated images may differ even without exposure bias, the analysis also uses a reference gap between real examples of the same class.

The resulting normalized ratio helps interpret how prediction-context divergence evolves across the sequence.

For discrete token models, a KL-divergence-based comparison is also available.

---

## 7. Experimental Analysis

The seven configurations support three main comparisons:

**RQ1 – Prediction Granularity**

Compare `token`, `nextx_c1`, `nextx_c2`, and `nextx_c4` to investigate the effects of cell size on generation quality and sampling latency.

**RQ2 – NCL Effectiveness**

Compare:

- `token` vs. `token_ncl`
- `nextx_c2` vs. `nextx_c2_ncl`

These comparisons isolate the effect of NCL within each prediction family.

**RQ3 – Prediction Head and Exposure Gap**

Compare `nextx_c2` with `nextx_c2_regress` and analyze the exposure-gap curves across discrete and continuous prediction configurations.

Cross-family training losses should not be compared directly because categorical cross-entropy and continuous regression/flow-matching objectives have different scales and interpretations.

Generation metrics and exposure-gap measurements provide more appropriate comparison criteria.

---

## 8. Compute Considerations & Limitations

The full experimental pipeline is designed for GPU execution.

For resource-constrained environments, the following settings can reduce computational requirements:

- Reduce batch size.
- Reduce model dimension and Transformer depth.
- Reduce the number of training epochs.
- Reduce the number of generated samples used for preliminary evaluation.

Important limitations:

- CPU smoke-test metrics are generated from synthetic data and must not be interpreted as Imagenette results.
- Full Imagenette experiments are required before drawing final conclusions about model quality.
- FID estimates are more reliable when computed with a sufficiently large number of generated samples.
- Sampling latency depends on hardware and evaluation settings.

---

## 9. Output Artifacts

Experiment outputs are organized by configuration under the runs directory.

Typical outputs include:

- Model checkpoints (`last.pt`).
- Training and evaluation metrics.
- Generated sample images.
- Exposure-gap measurements.
- Loss curves.
- FID-versus-latency comparisons.
- Summary tables and report figures.

The plotting script collects the available experiment outputs and generates visual comparisons.

---

## 10. Scope & Contribution

This repository contains **Pillar A: the xAR Baseline Suite** of the broader COMPSCI 682 project.

Its primary contribution is a controlled implementation for comparing discrete next-token prediction, continuous Next-X cell prediction, and Noisy Context Learning.

The implementation provides a shared tokenizer, modular model configurations, experiment orchestration, evaluation tools, and exposure-gap analysis.

**Course:** COMPSCI 682 – Neural Networks
**Institution:** University of Massachusetts Amherst
**Pillar:** A – xAR Baseline Suite
