import os
import fire
from datetime import datetime
from omegaconf import OmegaConf

from utils.inference import inference
from utils.logger import setup_logging, log_separator, remove_logger

def evaluate(
        eval_batch_size: int = 0,
        all_checkpoint_path: str = "",  
        config_path: str = "",
        eval_best: bool = False,
        with_final: bool = True,
        eval_mode: str = "eval", 
        ):
    
    config = OmegaConf.load(config_path)

    if all_checkpoint_path == "":
        print("Evaluation a base model")

    if "wandb" in config:
        del config["wandb"]

    if "hyperparameters" in config:
        del config["hyperparameters"]

    
    def get_checkpoint_dirs(all_checkpoint_path):
        checkpoint_dirs = []

        for item in os.listdir(all_checkpoint_path):
            item_path = os.path.join(all_checkpoint_path, item)
            
            if os.path.isdir(item_path) and item.startswith("checkpoint-"):
                checkpoint_dirs.append(item_path)

        checkpoint_dirs.sort(key=lambda x: int(x.split("-")[-1]), reverse=True)
        
        return checkpoint_dirs
    
    def mkdir_ckpt_log(ckpt_path):
        logging_dir = os.path.join(ckpt_path, "logs")
        os.makedirs(logging_dir, exist_ok=True)  
        log_path = os.path.join(logging_dir, f"evalation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        return log_path
    
    if eval_best:
        resume_from_checkpoint = all_checkpoint_path 
        log_dir = resume_from_checkpoint if resume_from_checkpoint != "" else os.path.join("./outputs", config.dataset.name, "base_model", os.path.basename(config.llm_model))
        log_path = mkdir_ckpt_log(log_dir)
        print(f"Evaluating {os.path.basename(log_dir)}")
        remove_logger()
        setup_logging(log_path, use_loggerwriter = False, config=config)
        inference(eval_batch_size = eval_batch_size, resume_from_checkpoint = resume_from_checkpoint, config=config, eval_mode = eval_mode)
        
    else:
        if with_final:
            final_checkpoint = os.path.join(all_checkpoint_path, "final_checkpoint")
            final_log_path = mkdir_ckpt_log(final_checkpoint)
            print("Evaluating final_checkpoint")
            remove_logger()
            setup_logging(final_log_path, use_loggerwriter = False, config=config)
            inference(eval_batch_size = eval_batch_size, resume_from_checkpoint = final_checkpoint, config=config, eval_mode = eval_mode)
        
        checkpoint_list = get_checkpoint_dirs(all_checkpoint_path)
        for resume_from_checkpoint in checkpoint_list:
            log_path = mkdir_ckpt_log(resume_from_checkpoint)
            print(f"Evaluating {os.path.basename(resume_from_checkpoint)}")
            remove_logger()
            setup_logging(log_path, use_loggerwriter = False, config=config)
            inference(eval_batch_size = eval_batch_size, resume_from_checkpoint = resume_from_checkpoint, config=config, eval_mode = eval_mode)

if __name__ == "__main__":
    fire.Fire(evaluate)