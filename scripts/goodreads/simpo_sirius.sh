torchrun --nproc_per_node 4 --master_port=17200 xdpo.py \
            --resume_from_checkpoint your_reference_model_checkpoint \
            --output_dir ./outputs \
            --config_path ./config/goodreads/sirius.yaml \
            --checkpoint_path None