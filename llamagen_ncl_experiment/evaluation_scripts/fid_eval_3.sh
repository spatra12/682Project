#!/usr/bin/env bash
# fid_eval_3.sh: run ON the Colab VM. Computes FID for a checkpoint against
# Imagenette's validation images (3,925 images, center-cropped to 256x256).
# Works for baseline and NCL checkpoints.
#
#   bash fid_eval_3.sh CHECKPOINT.pt NAME [NUM_IMAGES] [CFG]
#   bash fid_eval_3.sh $PROJECT/llamagen_baseline/0029000.pt baseline 5000 2.0
#   bash fid_eval_3.sh $PROJECT/llamagen_ncl_run_2/.../0029500.pt ncl 5000 2.0
#
# Generates NUM_IMAGES samples with random Imagenette classes (0-9), then computes
# Clean-FID and Inception Score (plus the IS of the real val images, once).
# Appends to $PROJECT/results/fid_results_cleanfid.csv.
#
# FID on a few thousand images is biased upward and isn't comparable to the
# papers' 50k-sample ImageNet numbers. Compare your models with each other, using
# the same NUM_IMAGES, CFG, SEED and reference set for all of them.
#
# Environment overrides:
#   PROJECT         default /content/drive/MyDrive/cs682/682_final_project
#   REPO_DIR        default $PROJECT/LlamaGen_NCL (must be the NCL repo, see below)
#   GPT_MODEL       default GPT-B
#   BATCH           default 32 (lower it if a T4 runs out of memory)
#   SEED            default 0
#   NCL_INFER_T     default 0 (clean context). Ignored by baseline checkpoints.
#   IMAGENETTE_DIR  default $PROJECT/imagenette2-320 if it exists, else /content/imagenette2-320
#
# Uses the repo's own autoregressive/sample/sample_c2i_ddp_imagenette.py (random
# classes 0-9). That script detects NCL checkpoints and raises an error if NCL
# weights don't load, so an NCL checkpoint can't silently fall back to a baseline model.
set -euo pipefail

CKPT="${1:?usage: bash fid_eval.sh CHECKPOINT.pt NAME [NUM_IMAGES] [CFG]}"
NAME="${2:?give a short name for this model, e.g. baseline}"
NUM="${3:-5000}"
CFG="${4:-2.0}"
PROJECT="${PROJECT:-/content/drive/MyDrive/cs682/682_final_project}"
REPO_DIR="${REPO_DIR:-$PROJECT/LlamaGen_NCL}"
GPT_MODEL="${GPT_MODEL:-GPT-B}"
BATCH="${BATCH:-32}"
SEED="${SEED:-0}"
NCL_INFER_T="${NCL_INFER_T:-0}"
if [ -z "${IMAGENETTE_DIR:-}" ]; then
  if [ -d "$PROJECT/imagenette2-320/val" ]; then IMAGENETTE_DIR="$PROJECT/imagenette2-320"
  else IMAGENETTE_DIR=/content/imagenette2-320; fi
fi
SAMP=autoregressive/sample/sample_c2i_ddp_imagenette.py
REF_DIR="$PROJECT/fid_ref/imagenette_val_256"     # kept on Drive, built once

# NAME used for output files: add _tT when sampling NCL with a noisy context
TAG="$NAME"
if python3 -c "import sys; sys.exit(0 if float('$NCL_INFER_T') > 0 else 1)"; then
  TAG="${NAME}_t${NCL_INFER_T}"
fi
GEN_ROOT="/content/fid_gen_${TAG}_cfg${CFG}_seed${SEED}"   # local disk: fast for thousands of PNGs

log() { echo "[$(date '+%F %T')] $*"; }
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
mkdir -p "$PROJECT/results" pretrained_models
[ -s pretrained_models/vq_ds16_c2i.pt ] || wget -q -O pretrained_models/vq_ds16_c2i.pt \
  https://huggingface.co/FoundationVision/LlamaGen/resolve/main/vq_ds16_c2i.pt

# ---- 1. reference set: Imagenette val, center-cropped to 256 (once) ----
if [ "$(find "$REF_DIR" -name '*.png' 2>/dev/null | wc -l)" -gt 0 ]; then
  log "reference set exists: $(find "$REF_DIR" -name '*.png' | wc -l) images"
else
  if [ ! -d "$IMAGENETTE_DIR/val" ]; then
    log "downloading Imagenette to $(dirname "$IMAGENETTE_DIR")"
    (cd "$(dirname "$IMAGENETTE_DIR")" && wget -q -nc https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz \
      && tar -xzf imagenette2-320.tgz)
  fi
  log "building reference set from $IMAGENETTE_DIR/val"
  mkdir -p "$REF_DIR"
  python3 - "$IMAGENETTE_DIR/val" "$REF_DIR" <<'EOF'
import sys
from pathlib import Path
from PIL import Image
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
n = 0
for p in sorted(src.rglob("*")):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    im = Image.open(p).convert("RGB")
    w, h = im.size
    s = min(w, h)                                   # center square crop, then resize
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    im = im.resize((256, 256), Image.BICUBIC)
    im.save(dst / f"{n:06d}.png")
    n += 1
print("reference images:", n)
EOF
fi

# ---- 2. generate samples with the repo's Imagenette sampler (classes 0-9) ----
# T4 has no bf16 support
PRECISION=bf16
if nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qi "T4"; then
  PRECISION=fp16
fi
ARGS=(--vq-ckpt ./pretrained_models/vq_ds16_c2i.pt --gpt-ckpt "$CKPT"
      --gpt-model "$GPT_MODEL" --image-size 256 --image-size-eval 256
      --cfg-scale "$CFG" --precision "$PRECISION"
      --num-fid-samples "$NUM" --per-proc-batch-size "$BATCH"
      --global-seed "$SEED" --ncl-infer-t "$NCL_INFER_T"
      --sample-dir "$GEN_ROOT")
log "checkpoint: $CKPT"
log "repo: $REPO_DIR | cfg $CFG | seed $SEED | precision $PRECISION | ncl-infer-t $NCL_INFER_T"

EXISTING=0
if [ -d "$GEN_ROOT" ]; then
  EXISTING=$(find "$GEN_ROOT" -name '*.png' | wc -l)
fi
if [ "$EXISTING" -ge "$NUM" ]; then
  log "found $EXISTING images already generated in $GEN_ROOT: skipping generation"
else
  log "generating ~$NUM images (cfg $CFG, seed $SEED) into $GEN_ROOT"
  rm -rf "$GEN_ROOT"
  torchrun --nproc_per_node=1 "$SAMP" "${ARGS[@]}"
fi

# folder with the most PNGs = the generated set
GEN_DIR=$(find "$GEN_ROOT" -name '*.png' -printf '%h\n' | sort | uniq -c | sort -rn | head -n 1 | awk '{print $2}')
[ -n "$GEN_DIR" ] || { log "ERROR: no generated PNGs found under $GEN_ROOT"; exit 1; }
N_GEN=$(find "$GEN_DIR" -maxdepth 1 -name '*.png' | wc -l)
log "generated images: $N_GEN in $GEN_DIR"

# ---- 3. Clean-FID + Inception Score ----
python3 -c "import cleanfid" 2>/dev/null || pip install -q clean-fid
python3 -c "import torch_fidelity" 2>/dev/null || pip install -q torch-fidelity
REF_IS_FILE="$PROJECT/fid_ref/ref_inception_score.txt"
log "computing Clean-FID and Inception Score"
SCORES=$(python3 - "$GEN_DIR" "$REF_DIR" "$REF_IS_FILE" <<'EOF'
import os, sys, torch
from cleanfid import fid
gen, ref, ref_is_file = sys.argv[1:4]
score = fid.compute_fid(gen, ref, mode="clean", num_workers=2, batch_size=50, device=torch.device("cuda"))

def inception_score(folder):
    try:
        import torch_fidelity
        m = torch_fidelity.calculate_metrics(input1=folder, cuda=True, isc=True, verbose=False)
        return m["inception_score_mean"], m["inception_score_std"]
    except Exception as e:
        print("WARN: Inception Score failed:", e, file=sys.stderr)
        return float("nan"), float("nan")

is_mean, is_std = inception_score(gen)
if os.path.exists(ref_is_file):
    ref_is = open(ref_is_file).read().split()[0]
else:                                   # IS of the real val images, computed once
    ref_is = f"{inception_score(ref)[0]}"
    open(ref_is_file, "w").write(ref_is + "\n")
print(f"{score} {is_mean} {is_std} {ref_is}")
EOF
)
read -r FID IS_MEAN IS_STD REF_IS <<< "$(tail -n 1 <<< "$SCORES")"
[ -n "$FID" ] || { log "ERROR: couldn't compute Clean-FID"; exit 1; }

RESULTS="$PROJECT/results/fid_results_cleanfid.csv"
mkdir -p "$(dirname "$RESULTS")"
[ -f "$RESULTS" ] || echo "date,name,checkpoint,num_images,cfg,clean_fid,is_mean,is_std,real_val_is" > "$RESULTS"
echo "$(date '+%F %T'),$TAG,$CKPT,$N_GEN,$CFG,$FID,$IS_MEAN,$IS_STD,$REF_IS" >> "$RESULTS"
log "Clean-FID ($TAG, $N_GEN images, cfg $CFG) = $FID"
log "Inception Score = $IS_MEAN +/- $IS_STD   (real Imagenette val images: $REF_IS)"
log "appended to $RESULTS"

# keep a few samples for the report; the rest are deleted with the VM
mkdir -p "$PROJECT/samples/fid_examples_${TAG}"
find "$GEN_DIR" -maxdepth 1 -name '*.png' | sort | head -n 64 \
  | xargs -I{} cp {} "$PROJECT/samples/fid_examples_${TAG}/"
