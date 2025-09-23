torchrun --nproc_per_node 1 --master_port=20001 eval.py \
            --eval_batch_size 64 \
            --all_checkpoint_path path \
            --config_path ./config/goodreads/sirius.yaml \
            --eval_best False \
            --with_final True