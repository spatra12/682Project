# Mitigating Exposure Bias in Autoregressive Visual Generation
Next-token vs. Next-X prediction and Noisy Context Learning (NCL) -- full code for the course project.

## 0. Setup
```bash
pip install -r requirements.txt
bash run_all.sh smoke     # 1-2 min, fake data on CPU: checks that every script runs
bash run_all.sh           # full pipeline (needs a GPU; downloads Imagenette automatically)
```

## 1. Pipeline (what each script does)
| Step | Script | What it does |
|---|---|---|
| 1 | `train_vqvae.py` | Trains an image tokenizer (VQ-VAE): image -> 16x16 grid of codes |
| 2 | `extract_features.py` | Encodes the dataset once; saves discrete tokens AND continuous embeddings |
| 3 | `train_ar.py` | Trains ONE autoregressive model (flags select the experiment) |
| 4 | `evaluate.py` | FID, Inception Score, inference latency, sample grid |
| 5 | `exposure_gap.py` | Step-wise exposure gap Delta_i (Research Question 3) |
| 6 | `plot_results.py` | Loss curves, exposure-gap plot, FID-vs-latency plot, results table |
| - | `sample.py` | Generate image grids for qualitative figures |
| - | `models.py` | `TokenAR`, `NextXAR`, NCL, flow-matching head |
| - | `vqvae.py`, `data.py`, `utils.py` | tokenizer, datasets, helpers |

## 2. Experiments <-> research questions
| Run name | Command flags | Answers |
|---|---|---|
| `token` | `--model token` | baseline (discrete next-token, N=256 steps) |
| `token_ncl` | `--model token --ncl` | RQ2: NCL on the discrete baseline (R2 "Discrete NCL-AR") |
| `nextx_c2` | `--model nextx --cell_size 2` | RQ1: next-cell (M=64 steps) vs next-token |
| `nextx_c2_ncl` | `--model nextx --cell_size 2 --ncl` | RQ2: NCL gain for next-cell vs. NCL gain for tokens |
| `nextx_c1`, `nextx_c4` | `--cell_size 1 / 4` | cell-size study (quality vs. efficiency) |
| `nextx_c2_regress` | `--head regress` | RQ3: plain MSE regression head vs. flow head |

RQ2 ("diminishing returns"): compare  FID(token) - FID(token_ncl)  with  FID(nextx_c2) - FID(nextx_c2_ncl).
RQ3: `exposure_gap.py` -> compare gap ratio / slope of discrete vs. continuous models; `fig_exposure_gap.png`.

## 3. Design decisions (good to mention in your report)
* **Same tokenizer for every model.** The VQ-VAE gives each grid position a discrete code (index) and a continuous
  vector (codebook embedding). Token models predict the index, Next-X models predict the vector, so both see the same information.
* **Next-X = cell-wise AR with a flow-matching head.** A cell is `c x c` latent positions. A causal transformer produces a feature
  `z_i`; a small MLP learns the velocity field `v(x_t, t | z_i)` (conditional OT flow matching, Euler sampling).
  The `regress` head implements the proposal's `L_patch = ||F(X_<i) - X_i||^2` directly; it is deterministic,
  so for a given class it will produce (nearly) identical images -- expected, and a useful ablation.
* **NCL.** Training only: the context fed to the transformer is corrupted, the target stays clean.
  Continuous: `x_noisy = (1-s) x + s eps`, `s ~ U(0, ncl_max)` per sample. Discrete: Gaussian noise on embeddings
  (`--ncl_mode embed`, default) or random token replacement (`--ncl_mode replace`).
  Only `--ncl_prob` (default 50%) of the samples get noise.
* **Exposure gap.** `Delta_i = ||F(X^_<i) - F(X*_<i)||^2` with F = hidden feature at step i. Real and generated images are different
  pictures, so we divide by a reference gap between two real images of the same class (`ratio`). Ratio ~ 1 = no exposure bias.
  Token models additionally get a KL-divergence version.
* **Latency.** Measured for the sampling loop only, without KV-cache for both families (fair comparison). Next-X needs
  M = N/c^2 transformer steps but `flow_steps` cheap head evaluations per step.
* **Losses are not comparable across families** (cross-entropy vs. regression-type loss). Compare convergence inside a family,
  and compare quality across families with FID / IS.

## 4. Scaling and time budget (rough, single modern GPU)
* Default: Imagenette (10 ImageNet classes), 128x128, 16x16 tokens. VQ-VAE ~30-60 min, each AR run ~20-60 min.
* Full resolution as in the proposal: `--image_size 256 --downsample 16` in `train_vqvae.py` (still a 16x16 grid).
  Use `data/` with the standard ImageNet layout `train/<class>/*.JPEG`, `val/<class>/*.JPEG`; limit data with `--max_per_class`.
* Too slow / out of memory? Lower `--batch_size`, `--dim 384 --depth 6`, `--epochs`, or `--num_samples` for FID.
* FID is only meaningful with several thousand samples; the first FID run downloads Inception weights.

## 5. Useful commands
```bash
# Look at samples (classifier-free guidance often improves quality: try --cfg_scale 2.0 / 3.0)
python sample.py --ckpt runs/nextx_c2/last.pt --vq_ckpt runs/vqvae/vqvae.pt --per_class 4 --cfg_scale 2.0 --out nextx.png
# Evaluate with guidance
python evaluate.py --ckpt runs/token/last.pt --vq_ckpt runs/vqvae/vqvae.pt --data_root data/imagenette2-160 --cfg_scale 2.0
# Upper bound: FID of VQ-VAE reconstructions (no generative model can beat this)
python evaluate.py --mode vq_recon --vq_ckpt runs/vqvae/vqvae.pt --data_root data/imagenette2-160 --out_dir runs/vqvae
```
