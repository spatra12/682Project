#!/usr/bin/env bash
# =============================================================================
# run_all.sh -- the complete experiment pipeline, from raw data to report figures.
# Usage:   bash run_all.sh            (full run)
#          bash run_all.sh smoke      (1-2 minute test with fake data, checks that everything runs)
# =============================================================================
set -e

MODE=${1:-full}

if [ "$MODE" = "smoke" ]; then
  DATA="--synthetic"
  RUNS=runs_smoke
  VQ_ARGS="--image_size 64 --downsample 4 --codebook_size 64 --embed_dim 16 --base_ch 32 --batch_size 16 --epochs 2"
  AR_SIZE="--dim 64 --depth 2 --heads 4 --head_width 64 --head_depth 2 --epochs 2 --batch_size 32 --warmup_steps 5 --log_every 2"
  EVAL_ARGS="--num_samples 16 --batch_size 8 --flow_steps 4"
  GAP_ARGS="--num_samples 32 --batch_size 16 --flow_steps 4"
else
  # ---- real data: Imagenette (10-class subset of ImageNet, ~1.5 GB incl. val) ----
  if [ ! -d data/imagenette2-160 ]; then
    mkdir -p data && cd data
    wget -q --show-progress https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz
    tar xzf imagenette2-160.tgz && rm imagenette2-160.tgz && cd ..
  fi
  DATA="--data_root data/imagenette2-160"
  RUNS=runs
  # 128x128 images, 8x downsampling -> 16x16 = 256 tokens per image
  VQ_ARGS="--image_size 128 --downsample 8 --codebook_size 1024 --embed_dim 32 --epochs 30 --batch_size 64"
  AR_SIZE="--dim 512 --depth 8 --heads 8 --epochs 60 --batch_size 128"
  EVAL_ARGS="--num_samples 5000 --batch_size 100"
  GAP_ARGS="--num_samples 500"
fi

VQ=$RUNS/vqvae/vqvae.pt
FEAT=$RUNS/features

# ---- 1) tokenizer + cached features ----
python train_vqvae.py $DATA $VQ_ARGS --out_dir $RUNS/vqvae
python extract_features.py $DATA --vq_ckpt $VQ --out_dir $FEAT

# ---- 2) train all models ----
# (a) next-token baseline, (b) discrete NCL-AR
python train_ar.py --feature_dir $FEAT --out_dir $RUNS/token          --model token $AR_SIZE
python train_ar.py --feature_dir $FEAT --out_dir $RUNS/token_ncl      --model token --ncl $AR_SIZE
# (c) next-cell (c=2), (d) next-cell + NCL
python train_ar.py --feature_dir $FEAT --out_dir $RUNS/nextx_c2       --model nextx --cell_size 2 $AR_SIZE
python train_ar.py --feature_dir $FEAT --out_dir $RUNS/nextx_c2_ncl   --model nextx --cell_size 2 --ncl $AR_SIZE
# (e) cell-size study (c=1 is "continuous next-token", c=4 is very coarse)
python train_ar.py --feature_dir $FEAT --out_dir $RUNS/nextx_c1       --model nextx --cell_size 1 $AR_SIZE
python train_ar.py --feature_dir $FEAT --out_dir $RUNS/nextx_c4       --model nextx --cell_size 4 $AR_SIZE
# (f) regression head instead of flow head (Research Question 3 ablation)
python train_ar.py --feature_dir $FEAT --out_dir $RUNS/nextx_c2_regress --model nextx --cell_size 2 --head regress $AR_SIZE

# ---- 3) evaluate: FID / IS / latency, samples, exposure gap ----
python evaluate.py --mode vq_recon --vq_ckpt $VQ $DATA --out_dir $RUNS/vqvae --batch_size 50
for r in token token_ncl nextx_c2 nextx_c2_ncl nextx_c1 nextx_c4 nextx_c2_regress; do
  python evaluate.py --ckpt $RUNS/$r/last.pt --vq_ckpt $VQ $DATA $EVAL_ARGS
  python exposure_gap.py --ckpt $RUNS/$r/last.pt --feature_dir $FEAT $GAP_ARGS
done

# ---- 4) figures + table ----
python plot_results.py --runs_dir $RUNS --out_dir $RUNS/report
echo "ALL DONE. See $RUNS/report/"
