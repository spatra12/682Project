#!/usr/bin/env bash
# fid_eval.sh: run ON the Colab VM. Computes FID for a checkpoint against
# Imagenette's validation images (3,925 images, center-cropped to 256x256).
#
#   bash fid_eval.sh CHECKPOINT.pt NAME [NUM_IMAGES] [CFG]
#   bash fid_eval.sh /content/drive/.../final/baseline_0029000_weights.pt baseline 5000 2.0
#
# Generates NUM_IMAGES samples with random Imagenette classes (0-9), then computes
# Clean-FID and Inception Score (plus the IS of the real val images, once).
# Appends to $PROJECT/results/fid_results_cleanfid.csv.
#
# FID on a few thousand images is biased upward and isn't comparable to the
# papers' 50k-sample ImageNet numbers. Compare your models with each other, using
# the same NUM_IMAGES, CFG and reference set for all of them.
set -euo pipefail

CKPT="${1:?usage: bash fid_eval.sh CHECKPOINT.pt NAME [NUM_IMAGES] [CFG]}"
NAME="${2:?give a short name for this model, e.g. baseline}"
NUM="${3:-5000}"
CFG="${4:-2.0}"
PROJECT="${PROJECT:-/content/drive/MyDrive/cs682/682_final_project}"
REPO_DIR="${REPO_DIR:-$PROJECT/LlamaGen}"
GPT_MODEL="${GPT_MODEL:-GPT-B}"
BATCH="${BATCH:-32}"
REF_DIR="$PROJECT/fid_ref/imagenette_val_256"     # kept on Drive, built once
GEN_ROOT="/content/fid_gen_${NAME}_cfg${CFG}"       # local disk: fast for thousands of PNGs

log() { echo "[$(date '+%F %T')] $*"; }
# turn a relative checkpoint path into an absolute one before changing folders
[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT (from $(pwd))"; exit 1; }
CKPT="$(realpath "$CKPT")"

cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
mkdir -p "$PROJECT/results" pretrained_models
[ -s pretrained_models/vq_ds16_c2i.pt ] || wget -q -O pretrained_models/vq_ds16_c2i.pt \
  https://huggingface.co/FoundationVision/LlamaGen/resolve/main/vq_ds16_c2i.pt

# ---- 1. reference set: Imagenette val, center-cropped to 256 (once) ----
if [ "$(find "$REF_DIR" -name '*.png' 2>/dev/null | wc -l)" -gt 0 ]; then
  log "reference set exists: $(find "$REF_DIR" -name '*.png' | wc -l) images"
else
  if [ ! -d /content/imagenette2-320/val ]; then
    log "downloading Imagenette"
    (cd /content && wget -q -nc https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz \
      && tar -xzf imagenette2-320.tgz)
  fi
  log "building reference set"
  mkdir -p "$REF_DIR"
  python3 - /content/imagenette2-320/val "$REF_DIR" <<'EOF'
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

# ---- 2. generate samples with LlamaGen's batch sampler, restricted to classes 0-9 ----
DDP_PY=$(grep -o 'autoregressive/[^ ]*\.py' scripts/autoregressive/sample_c2i.sh 2>/dev/null | head -n 1 || true)
[ -n "$DDP_PY" ] || DDP_PY=autoregressive/sample/sample_c2i_ddp.py
[ -f "$DDP_PY" ] || { log "ERROR: batch sampling script not found ($DDP_PY)"; exit 1; }
SAMP="${DDP_PY%.py}_imagenette.py"
cp "$DDP_PY" "$SAMP"
# random class per image: 0..num_classes-1 -> 0..9
sed -i '/torch.randint(0, args.num_classes/ s/args.num_classes/10/' "$SAMP"
if ! grep -q "torch.randint(0, 10" "$SAMP"; then
  log "ERROR: couldn't find the random class line in $DDP_PY."
  log "Open $SAMP, find where class labels are drawn with torch.randint(0, args.num_classes, ...),"
  log "change the upper bound to 10, then rerun."
  exit 1
fi
sed -i 's/torch.load(args.gpt_ckpt, map_location="cpu")/torch.load(args.gpt_ckpt, map_location="cpu", weights_only=False)/' "$SAMP"

HELP="$(python3 "$SAMP" --help 2>&1 || true)"
ARGS=(--vq-ckpt ./pretrained_models/vq_ds16_c2i.pt --gpt-ckpt "$CKPT"
      --gpt-model "$GPT_MODEL" --image-size 256 --cfg-scale "$CFG")
grep -q -- "--image-size-eval" <<< "$HELP" && ARGS+=(--image-size-eval 256)
if grep -q -- "--precision" <<< "$HELP" && nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "T4"; then
  ARGS+=(--precision fp16)                          # T4 has no bf16 support
fi
grep -q -- "--num-fid-samples" <<< "$HELP" && ARGS+=(--num-fid-samples "$NUM")
grep -q -- "--per-proc-batch-size" <<< "$HELP" && ARGS+=(--per-proc-batch-size "$BATCH")
if grep -q -- "--sample-dir" <<< "$HELP"; then
  ARGS+=(--sample-dir "$GEN_ROOT")
else
  GEN_ROOT="$REPO_DIR/samples"      # script writes to its default folder
fi
grep -q -- "--num-fid-samples" <<< "$HELP" \
  || log "WARN: no --num-fid-samples option; the script's default count will be used"

EXISTING=0
if [ -d "$GEN_ROOT" ]; then
  EXISTING=$(find "$GEN_ROOT" -name '*.png' | wc -l)
fi
if [ "$EXISTING" -ge "$NUM" ]; then
  log "found $EXISTING images already generated in $GEN_ROOT: skipping generation"
else
  log "generating ~$NUM images (cfg $CFG) into $GEN_ROOT"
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
echo "$(date '+%F %T'),$NAME,$CKPT,$N_GEN,$CFG,$FID,$IS_MEAN,$IS_STD,$REF_IS" >> "$RESULTS"
log "Clean-FID ($NAME, $N_GEN images, cfg $CFG) = $FID"
log "Inception Score = $IS_MEAN +/- $IS_STD   (real Imagenette val images: $REF_IS)"
log "appended to $RESULTS"

# keep a few samples for the report; the rest are deleted with the VM
mkdir -p "$PROJECT/samples/fid_examples_${NAME}"
find "$GEN_DIR" -maxdepth 1 -name '*.png' | sort | head -n 64 \
  | xargs -I{} cp {} "$PROJECT/samples/fid_examples_${NAME}/"
