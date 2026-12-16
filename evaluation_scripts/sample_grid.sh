#!/usr/bin/env bash
# sample_grid.sh: run ON the Colab VM. Makes a 10x4 sample grid from a checkpoint:
# one row per Imagenette class, 4 samples each.
#
#   bash sample_grid.sh CHECKPOINT.pt [NAME] [CFG]
#   bash sample_grid.sh /content/drive/.../final/baseline_0029000_weights.pt baseline 2.0
#
# Saves $PROJECT/samples/grid_NAME_cfgCFG.png. Use the same CFG and seed for every
# model you compare.
set -euo pipefail

CKPT="${1:?usage: bash sample_grid.sh CHECKPOINT.pt [NAME] [CFG]}"
NAME="${2:-model}"
CFG="${3:-2.0}"
PROJECT="${PROJECT:-/content/drive/MyDrive/cs682/682_final_project}"
REPO_DIR="${REPO_DIR:-$PROJECT/LlamaGen}"
GPT_MODEL="${GPT_MODEL:-GPT-B}"
OUT="$PROJECT/samples/grid_${NAME}_cfg${CFG}.png"

# turn a relative checkpoint path into an absolute one before changing folders
[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT (from $(pwd))"; exit 1; }
CKPT="$(realpath "$CKPT")"

cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p "$PROJECT/samples" pretrained_models
[ -s pretrained_models/vq_ds16_c2i.pt ] || wget -q -O pretrained_models/vq_ds16_c2i.pt \
  https://huggingface.co/FoundationVision/LlamaGen/resolve/main/vq_ds16_c2i.pt

# Copy of the sampling script: classes 0-9, four of each, in order (rows of 4 = one class per row)
SAMP=autoregressive/sample/sample_grid_imagenette.py
cp autoregressive/sample/sample_c2i.py "$SAMP"
sed -i 's/class_labels = \[[^]]*\]/class_labels = [c for c in range(10) for _ in range(4)]/' "$SAMP"
if ! grep -q "class_labels = \[c for c in range(10)" "$SAMP"; then
  echo "ERROR: couldn't find 'class_labels = [...]' in sample_c2i.py. Edit $SAMP by hand."
  exit 1
fi
sed -i 's/torch.load(args.gpt_ckpt, map_location="cpu")/torch.load(args.gpt_ckpt, map_location="cpu", weights_only=False)/' "$SAMP"

ARGS=(--vq-ckpt ./pretrained_models/vq_ds16_c2i.pt --gpt-ckpt "$CKPT"
      --gpt-model "$GPT_MODEL" --image-size 256)
HELP="$(python3 "$SAMP" --help 2>&1 || true)"
grep -q -- "--cfg-scale" <<< "$HELP" && ARGS+=(--cfg-scale "$CFG")
grep -q -- "--seed" <<< "$HELP" && ARGS+=(--seed 0)
if grep -q -- "--precision" <<< "$HELP" && nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "T4"; then
  ARGS+=(--precision fp16)                          # T4 has no bf16 support
fi

python3 "$SAMP" "${ARGS[@]}"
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
