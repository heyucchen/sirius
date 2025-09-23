import logging
import torch
from transformers import Trainer, TrainerCallback, TrainingArguments,TrainerState, TrainerControl

from utils.logger import log_separator

class CustomCallback(TrainerCallback):
    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs, **kwargs):
        try:
            if args.local_rank in [-1, 0]: 
                control.should_log = False
                logging.info(logs)
        except KeyboardInterrupt:
            
            self.save_checkpoint(args.output_dir, state)
            raise KeyboardInterrupt 
        
    def on_train_begin(self, args, state, control, **kwargs):
        print("Training begins...")

    def save_checkpoint(self, args: TrainingArguments, state: TrainerState):
        checkpoint_dir = f"{args.output_dir}/checkpoint-{state.global_step}"

        state.save_to_checkpoint(checkpoint_dir)
        self.model.save_pretrained(checkpoint_dir)

        if hasattr(self, 'tokenizer'):
            self.tokenizer.save_pretrained(checkpoint_dir)

        if self.optimizer is not None:
            torch.save(self.optimizer.state_dict(), f"{checkpoint_dir}/optimizer.pt")
        if self.lr_scheduler is not None:
            torch.save(self.lr_scheduler.state_dict(), f"{checkpoint_dir}/scheduler.pt")
