torchrun --nproc_per_node 4 --master_port=10000 sft.py \
            --output_dir ./outputs \
            --config_path ./config/steam/sft.yaml \
            --checkpoint_path None
