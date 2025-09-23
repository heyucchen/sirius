import os

def get_latest_checkpoint(output_dir):
    if not os.path.exists(output_dir):
        print(f"Path: {output_dir} does not exist!")
        return None

    checkpoint_dirs = [
        d for d in os.listdir(output_dir)
        if os.path.isdir(os.path.join(output_dir, d)) and d.startswith("checkpoint-")
    ]

    if not checkpoint_dirs:
        print(f"No checkpoint under path: {output_dir}")
        return None

    checkpoint_dirs = sorted(
        checkpoint_dirs,
        key=lambda x: int(x.split("-")[1]),  
        reverse=True                         
    )

    latest_checkpoint = os.path.join(output_dir, checkpoint_dirs[0])
    print(f"The latest checkpoint: {latest_checkpoint}")
    return latest_checkpoint

def get_checkpoint_log_file(output_dir):
    log_dir = os.join(output_dir, "logs")

    if not os.path.exists(log_dir):
        print(f"Path: {log_dir} does not exist!")
        return None

    log_files = [
        f for f in os.listdir(log_dir)
        if os.path.isfile(os.path.join(log_dir, f)) and f.startswith("training_")
    ]

    if not log_files:
        print("No training log!")
        return None

    log_files = sorted(
        log_files,
        key=lambda x: x.split("_")[1].split(".")[0], 
        reverse=True                               
    )

    latest_log_file = os.path.join(log_dir, log_files[0])
    print(f"Training log: {latest_log_file}")
    return latest_log_file