#!/usr/bin/env bash
# sample_grid.sh: run ON the Colab VM. Makes a 10x4 sample grid from a checkpoint:
# one row per Imagenette class, 4 samples each. Works for baseline and NCL checkpoints.
#
#   bash sample_grid.sh CHECKPOINT.pt [NAME] [CFG]
#   bash sample_grid.sh $PROJECT/llamagen_baseline/0029000.pt baseline 2.0
#   bash sample_grid.sh $PROJECT/llamagen_ncl_run_2/.../0029500.pt ncl 2.0
#
# Saves $PROJECT/samples/grid_NAME_cfgCFG.png (with _tT added if NCL_INFER_T > 0).
# Use the same CFG and SEED for every model you compare.
#
# Environment overrides:
#   PROJECT       default /content/drive/MyDrive/cs682/682_final_project
#   REPO_DIR      default $PROJECT/LlamaGen_NCL (must be the NCL repo, see below)
#   GPT_MODEL     default GPT-B
#   SEED          default 0
#   NCL_INFER_T   default 0 (clean context). Ignored by baseline checkpoints.
#
# Uses the repo's own autoregressive/sample/sample_grid_imagenette.py. That script
# detects NCL checkpoints and raises an error if NCL weights don't load, so an
# NCL checkpoint can't silently fall back to a baseline model.
set -euo pipefail

CKPT="${1:?usage: bash sample_grid.sh CHECKPOINT.pt [NAME] [CFG]}"
NAME="${2:-model}"
CFG="${3:-2.0}"
PROJECT="${PROJECT:-/content/drive/MyDrive/cs682/682_final_project}"
REPO_DIR="${REPO_DIR:-$PROJECT/LlamaGen_NCL}"
GPT_MODEL="${GPT_MODEL:-GPT-B}"
SEED="${SEED:-0}"
NCL_INFER_T="${NCL_INFER_T:-0}"
SAMP=autoregressive/sample/sample_grid_imagenette.py

SUFFIX=""
if python3 -c "import sys; sys.exit(0 if float('$NCL_INFER_T') > 0 else 1)"; then
  SUFFIX="_t${NCL_INFER_T}"
fi
OUT="$PROJECT/samples/grid_${NAME}_cfg${CFG}${SUFFIX}.png"

# turn a relative checkpoint path into an absolute one before changing folders
[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT (from $(pwd))"; exit 1; }
CKPT="$(realpath "$CKPT")"

# ---- make sure REPO_DIR is the NCL repo ----
[ -d "$REPO_DIR" ] || { echo "ERROR: REPO_DIR not found: $REPO_DIR"; exit 1; }
cd "$REPO_DIR"
if ! grep -q "def embed_image_tokens" autoregressive/models/gpt.py; then
  echo "ERROR: $REPO_DIR has no NCL code in autoregressive/models/gpt.py."
  echo "Point REPO_DIR at LlamaGen_NCL. The upstream repo loads weights with strict=False"
  echo "and would silently drop an NCL checkpoint's noise layers."
  exit 1
fi
[ -f "$SAMP" ] || { echo "ERROR: $SAMP not found in $REPO_DIR"; exit 1; }

export PYTHONPATH="$REPO_DIR"
mkdir -p "$PROJECT/samples" pretrained_models
[ -s pretrained_models/vq_ds16_c2i.pt ] || wget -q -O pretrained_models/vq_ds16_c2i.pt \
  https://huggingface.co/FoundationVision/LlamaGen/resolve/main/vq_ds16_c2i.pt

# T4 has no bf16 support
PRECISION=bf16
if nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qi "T4"; then
  PRECISION=fp16
fi

echo "checkpoint: $CKPT"
echo "repo: $REPO_DIR | cfg $CFG | seed $SEED | precision $PRECISION | ncl-infer-t $NCL_INFER_T"
rm -f sample_c2i.png
python3 "$SAMP" \
  --vq-ckpt ./pretrained_models/vq_ds16_c2i.pt \
  --gpt-ckpt "$CKPT" \
  --gpt-model "$GPT_MODEL" \
  --image-size 256 \
  --cfg-scale "$CFG" \
  --seed "$SEED" \
  --precision "$PRECISION" \
  --ncl-infer-t "$NCL_INFER_T"

[ -f sample_c2i.png ] || { echo "ERROR: sampler finished but sample_c2i.png wasn't written"; exit 1; }
mv sample_c2i.png "$OUT"
echo "saved $OUT"
cat <<'EOF'
Rows (top to bottom) = Imagenette classes 0-9:
  0 tench            5 French horn
  1 English springer 6 garbage truck
  2 cassette player  7 gas pump
  3 chain saw        8 golf ball
  4 church           9 parachute
EOF
