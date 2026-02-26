# This script is used to train TabICL for the second stage of the curriculum learning

# ----------------------------------
# Generate prior datasets on the fly
# ----------------------------------

torchrun --standalone --nproc_per_node=1 /path/to/tabicl/train/run.py \
            --wandb_log True \
            --wandb_project TabICL \
            --wandb_name Stage2 \
            --wandb_dir /my/wandb/dir \
            --wandb_mode online \
            --device cuda \
            --dtype float32 \
            --np_seed 42 \
            --torch_seed 42 \
            --max_steps 40000 \
            --batch_size 64 \
            --micro_batch_size 1 \
            --lr 1e-4 \
            --scheduler cosine_warmup \
            --warmup_proportion 0.02 \
            --gradient_clipping 10.0 \
            --optimizer muon \
            --weight_decay 0.01 \
            --cautious_weight_decay True \
            --prior_type mix_scm \
            --prior_device cpu \
            --batch_size_per_gp 2 \
            --min_features 2 \
            --max_features 100 \
            --max_classes 10 \
            --min_seq_len 400 \
            --max_seq_len 10240 \
            --log_seq_len True \
            --seq_len_per_gp True \
            --min_train_size 0.8 \
            --max_train_size 0.8 \
            --embed_dim 128 \
            --col_num_blocks 3 \
            --col_nhead 8 \
            --col_num_inds 128 \
            --row_num_blocks 3 \
            --row_nhead 8 \
            --row_num_cls 4 \
            --row_rope_base 100000 \
            --icl_num_blocks 12 \
            --icl_nhead 8 \
            --ff_factor 2 \
            --norm_first True \
            --checkpoint_dir /my/stage2/checkpoint/dir \
            --checkpoint_path /my/stage1/checkpoint/dir/step-{latest}.ckpt \
            --save_temp_every 5 \
            --save_perm_every 100 \
            --only_load_model True


# ------------------------------------------------------
# Save prior datasets to disk and load them for training
# ------------------------------------------------------

# Saving to disk
python /path/to/tabicl/prior/genload.py \
    --save_dir /my/stage2/prior/dir \
    --np_seed 42 \
    --torch_seed 42 \
    --num_batches 40000 \
    --resume_from 0 \
    --batch_size 64 \
    --batch_size_per_gp 2 \
    --prior_type mix_scm \
    --min_features 2 \
    --max_features 100 \
    --max_classes 10 \
    --min_seq_len 400 \
    --max_seq_len 10240 \
    --log_seq_len True \
    --seq_len_per_gp True \
    --min_train_size 0.8 \
    --max_train_size 0.8 \
    --n_jobs -1 \
    --num_threads_per_generate 1 \
    --device cpu

# Loading from disk and training
torchrun --standalone --nproc_per_node=1 /path/to/tabicl/train/run.py \
            --wandb_log True \
            --wandb_project TabICL \
            --wandb_name Stage2 \
            --wandb_dir /my/wandb/dir \
            --wandb_mode online \
            --device cuda \
            --dtype float32 \
            --np_seed 42 \
            --torch_seed 42 \
            --max_steps 40000 \
            --batch_size 64 \
            --micro_batch_size 1 \
            --lr 1e-4 \
            --scheduler cosine_warmup \
            --warmup_proportion 0.02 \
            --gradient_clipping 10.0 \
            --optimizer muon \
            --weight_decay 0.01 \
            --cautious_weight_decay True \
            --prior_dir /my/stage2/prior/dir \
            --load_prior_start 0 \
            --delete_after_load False \
            --prior_device cpu \
            --embed_dim 128 \
            --col_num_blocks 3 \
            --col_nhead 8 \
            --col_num_inds 128 \
            --row_num_blocks 3 \
            --row_nhead 8 \
            --row_num_cls 4 \
            --row_rope_base 100000 \
            --icl_num_blocks 12 \
            --icl_nhead 8 \
            --ff_factor 2 \
            --norm_first True \
            --checkpoint_dir /my/stage2/checkpoint/dir \
            --checkpoint_path /my/stage1/checkpoint/dir/step-{latest}.ckpt \
            --save_temp_every 5 \
            --save_perm_every 100 \
            --only_load_model True
