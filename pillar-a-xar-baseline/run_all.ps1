
# =============================================================================
# run_all.ps1 -- Windows PowerShell version of run_all.sh
# Usage:  .\run_all.ps1            (full run)
#         .\run_all.ps1 smoke      (1-2 minute test with fake data)
# If PowerShell blocks the script:  Set-ExecutionPolicy -Scope Process Bypass
# =============================================================================
param([string]$Mode = "full")
$ErrorActionPreference = "Stop"

# Run "python <args>" and stop immediately if it fails.
function Run {
    & python @args
    if ($LASTEXITCODE -ne 0) { throw "Command failed: python $args" }
}

if ($Mode -eq "smoke") {
    $DATA = @("--synthetic"); $RUNS = "runs_smoke"
    $VQ_ARGS  = "--image_size 64 --downsample 4 --codebook_size 64 --embed_dim 16 --base_ch 32 --batch_size 16 --epochs 2".Split(" ")
    $AR_SIZE  = "--dim 64 --depth 2 --heads 4 --head_width 64 --head_depth 2 --epochs 2 --batch_size 32 --warmup_steps 5 --log_every 2".Split(" ")
    $EVAL_ARGS = "--num_samples 16 --batch_size 8 --flow_steps 4".Split(" ")
    $GAP_ARGS  = "--num_samples 32 --batch_size 16 --flow_steps 4".Split(" ")
} else {
    if (-not (Test-Path "data\imagenette2-160\train")) {
        New-Item -ItemType Directory -Force -Path data | Out-Null
        if (-not (Test-Path "data\imagenette2-160.tgz")) {
            Invoke-WebRequest "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz" -OutFile "data\imagenette2-160.tgz"
        }
        tar -xzf "data\imagenette2-160.tgz" -C data
        Remove-Item "data\imagenette2-160.tgz"
    }
    $DATA = @("--data_root", "data/imagenette2-160"); $RUNS = "runs"
    $VQ_ARGS  = "--image_size 128 --downsample 8 --codebook_size 1024 --embed_dim 32 --epochs 30 --batch_size 64".Split(" ")
    $AR_SIZE  = "--dim 512 --depth 8 --heads 8 --epochs 60 --batch_size 128".Split(" ")
    $EVAL_ARGS = "--num_samples 5000 --batch_size 100".Split(" ")
    $GAP_ARGS  = "--num_samples 500".Split(" ")
}

$VQ = "$RUNS/vqvae/vqvae.pt"; $FEAT = "$RUNS/features"

# 1) tokenizer + cached features
Run train_vqvae.py @DATA @VQ_ARGS --out_dir "$RUNS/vqvae"
Run extract_features.py @DATA --vq_ckpt $VQ --out_dir $FEAT

# 2) train all models
Run train_ar.py --feature_dir $FEAT --out_dir "$RUNS/token"            --model token @AR_SIZE
Run train_ar.py --feature_dir $FEAT --out_dir "$RUNS/token_ncl"        --model token --ncl @AR_SIZE
Run train_ar.py --feature_dir $FEAT --out_dir "$RUNS/nextx_c2"         --model nextx --cell_size 2 @AR_SIZE
Run train_ar.py --feature_dir $FEAT --out_dir "$RUNS/nextx_c2_ncl"     --model nextx --cell_size 2 --ncl @AR_SIZE
Run train_ar.py --feature_dir $FEAT --out_dir "$RUNS/nextx_c1"         --model nextx --cell_size 1 @AR_SIZE
Run train_ar.py --feature_dir $FEAT --out_dir "$RUNS/nextx_c4"         --model nextx --cell_size 4 @AR_SIZE
Run train_ar.py --feature_dir $FEAT --out_dir "$RUNS/nextx_c2_regress" --model nextx --cell_size 2 --head regress @AR_SIZE

# 3) evaluate
Run evaluate.py --mode vq_recon --vq_ckpt $VQ @DATA --out_dir "$RUNS/vqvae" --batch_size 50

foreach ($r in "token","token_ncl","nextx_c2","nextx_c2_ncl","nextx_c1","nextx_c4","nextx_c2_regress") {
    Run evaluate.py --ckpt "$RUNS/$r/last.pt" --vq_ckpt $VQ @DATA @EVAL_ARGS
    Run exposure_gap.py --ckpt "$RUNS/$r/last.pt" --feature_dir $FEAT @GAP_ARGS
}

# 4) figures + table
Run plot_results.py --runs_dir $RUNS --out_dir "$RUNS/report"
Write-Host "ALL DONE. See $RUNS/report/"
