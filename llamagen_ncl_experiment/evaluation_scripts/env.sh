export PROJECT=/content/drive/MyDrive/cs682/682_final_project/llamagen_ncl_experiment
export PYTHONPATH=$PROJECT/LlamaGen_NCL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# create the output folders the training and eval commands write to (no-op if they exist)
mkdir -p "$PROJECT/llamagen_run" "$PROJECT/llamagen_run/baseline" "$PROJECT/llamagen_run/ncl" \
         "$PROJECT/llamagen_run/baseline/llamagen_ckpt"  "$PROJECT/llamagen_run/ncl/llamagen_ckpt" \
         "$PROJECT/llamagen_run/baseline/logs" "$PROJECT/llamagen_run/ncl/logs"