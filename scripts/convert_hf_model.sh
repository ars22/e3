LOCAL_DIR=/project/flame/myang4/eft-e3-post-training/prefix-no-suffix-filtered/global_step_60/actor
TARGET_DIR=/project/flame/myang4/eft-e3-post-training/prefix-no-suffix-filtered/global_step_60/hf

python scripts/model_merger.py --backend fsdp \
    --hf_model_path CMU-AIRe/e3-1.7B \
    --local_dir $LOCAL_DIR \
    --target_dir $TARGET_DIR \
    --hf_upload_path d1shs0ap/e3-rl-prefix_no_suffix_filter

python scripts/save_tokenizer.py \
    --hf_model_path CMU-AIRe/e3-1.7B \
    --target_dir $TARGET_DIR \
    --hf_upload_path d1shs0ap/e3-rl-prefix_no_suffix_filter

