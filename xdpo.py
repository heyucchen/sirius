import os
import torch
import re
import random
import importlib
from datetime import datetime
from omegaconf import OmegaConf

from utils.logger import setup_logging, log_separator
from utils.dist import is_main_process
from utils.transformers_custom import CustomCallback
from utils.load_ckpt import get_latest_checkpoint, get_checkpoint_log_file

from peft import get_peft_config, get_peft_model, get_peft_model_state_dict, LoraConfig, TaskType, PeftModel
from transformers import AutoTokenizer, TrainingArguments, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset
# from trl import DPOTrainer
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
# from utils import find_all_linear_names, print_trainable_parameters
from transformers import LlamaForCausalLM, LlamaTokenizer

from Prompt import Prompt

import torch
import bitsandbytes as bnb
from accelerate import Accelerator
import fire

random.seed(1958)
def train(
    output_dir="",
    resume_from_checkpoint: str = "",  
    config_path: str = "",
    checkpoint_path: str = None
):
    config = OmegaConf.load(config_path)

    if checkpoint_path == None:
        if is_main_process():
            current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = os.path.join(output_dir, config.dataset.name, config.method_name, f"{current_time}")
            os.makedirs(output_path, exist_ok=True)

        nproc_per_node = int(os.environ.get('WORLD_SIZE', 1))
        batch_all_node = config.hyperparameters.batch_size_per_gpu * nproc_per_node

        if config.hyperparameters.batch_size % batch_all_node == 0:
            gradient_accumulation_steps = config.hyperparameters.batch_size/batch_all_node
        else:
            raise ValueError(
                f"Invalid total batch size: {config.hyperparameters.batch_size} "
                f"is not a multiple of {batch_all_node}."
            )
        
        if 'para_lambda' in config.hyperparameters:
            if config.loss.with_nll == False:
                config.hyperparameters.para_lambda = 0  
        else:
            pass

        if 'delta' in config.hyperparameters:
            if config.loss.use_drdpo == False:
                config.hyperparameters.delta = 0  
        else:
            pass

        if 'prob_model' in config.loss:
            if config.loss.prob_model == "relu":
                config.hyperparameters.beta = 1
                

        logging_dir = os.path.join(output_path, "logs")
        os.makedirs(logging_dir, exist_ok=True)  
        
        config_filename = os.path.join(logging_dir, f"training_config.yaml")
        OmegaConf.save(config, config_filename)

        log_filename = os.path.join(logging_dir, f"training_{current_time}.log")
        setup_logging(log_filename, use_loggerwriter = False, config=config)

    else:
        print("正在从checkpoint恢复训练...")
        output_path = checkpoint_path

        checkpoint_config_path = os.join(checkpoint_path, "logs", "training_config.yaml")
        config_checkpoint = OmegaConf.load(checkpoint_config_path)
        if config_checkpoint != config:
            diff = OmegaConf.to_container(OmegaConf.diff(config_checkpoint, config))
            error_message = f"Checkpoint config must same as training config!\n The difference are：\n{diff}"
            raise ValueError(error_message)

        log_filename = get_checkpoint_log_file(checkpoint_path)

        resume_from_checkpoint = get_latest_checkpoint(checkpoint_path)

    log_separator("Starting Training")
    os.environ['WANDB_PROJECT'] = config.wandb.wandb_project

    data_files = {
        "train": os.path.join(config.dataset.path, f"{config.dataset.name}-train.json"),
        "validation": os.path.join(config.dataset.path, f"{config.dataset.name}-val.json"),
    }

    def convert_dict_to_prompt(d:dict):
        t = Prompt(config.dataset.prompt)
        d["historyList"] = d["historyList"].split("::") if isinstance(d["historyList"], str) else d["historyList"]
        t.historyList = d["historyList"]
        t.itemList = d["itemList"]
        t.trueSelection = d["trueSelection"]
        return t

    def process_data(examples):
        dic = {"prompt":[], "chosen":[]}
        for i in range(1, config.hyperparameters.neg_num+1):
            dic[f"rejected{i}"] = []
        columns = list(examples.keys())
        for i in range(len(examples[columns[0]])):
            data_point = {}
            data_point["trueSelection"] = examples["trueSelection"][i]
            data_point["itemList"] = examples["itemList"][i]
            data_point["historyList"] = examples["historyList"][i]  
            t = convert_dict_to_prompt(data_point)
            prompt = str(t)
            chosen = data_point["trueSelection"]
            negative_items = [item for item in data_point["itemList"] if item != data_point["trueSelection"]]
            sample_negs = random.sample(negative_items, config.hyperparameters.neg_num)
            dic["prompt"].append(prompt)
            dic["chosen"].append(chosen)
            cnt = 0  
            for rejected in sample_negs:
                cnt += 1
                dic[f"rejected{cnt}"].append(rejected)
        return dic
    
    def generate_and_tokenize_prompt(data_point):
        t = convert_dict_to_prompt(data_point)
        prompt = str(t)
        dic = data_point
        dic["generate_prompt"] = prompt[:-1]
        return dic

    data = load_dataset("json", data_files=data_files)

    columns = data["train"].column_names
    train_data = data["train"].map(process_data, remove_columns=columns, \
                                    num_proc=8, batched=True).shuffle(seed=42)
    print(train_data)

    # random 2000 samples for validation
    val_data = data["validation"].map(process_data, remove_columns=columns, \
                                        num_proc=8, batched=True).shuffle(seed=42)
    if val_data.num_rows > 2000:
        val_data = val_data.select(range(2000))
    
    print(val_data)


    device_index = Accelerator().process_index
    device_map = {"": device_index}
        
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


    base_model = LlamaForCausalLM.from_pretrained(config.llm_model, 
                                                device_map=device_map, 
                                                # load_in_8bit=True,
                                                # torch_dtype=torch.bfloat16,
                                                quantization_config=bnb_config)
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)
    base_model = PeftModel.from_pretrained(base_model, resume_from_checkpoint, 
                                        is_trainable=True)
    # print_trainable_parameters(base_model)
    base_model.print_trainable_parameters()

    model_ref = LlamaForCausalLM.from_pretrained(config.llm_model,
                                                device_map=device_map, 
                                                # load_in_8bit=True,
                                                # torch_dtype=torch.bfloat16,
                                                quantization_config=bnb_config)

    if config.loss.use_ref:
        reference_model = PeftModel.from_pretrained(model_ref, resume_from_checkpoint)
        reference_model.print_trainable_parameters()
    else:
        reference_model = None


    if "Llama-2" in config.llm_model:
        tokenizer = LlamaTokenizer.from_pretrained(config.llm_model)
        tokenizer.pad_token_id = (0)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.llm_model)
        
    tokenizer.padding_side = "left"  # Fix weird overflow issue with fp16 training

    run_name = f"{config.wandb.wandb_name}_{config.llm_model.split('/')[-1]}"

    training_args = TrainingArguments(
        per_device_train_batch_size=config.hyperparameters.batch_size_per_gpu,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing =True,
        max_grad_norm= 0.3,
        num_train_epochs=config.hyperparameters.num_train_epochs, 
        learning_rate=config.hyperparameters.learning_rate,
        bf16=True,
        save_strategy="steps",
        save_steps=config.hyperparameters.eval_step,
        save_total_limit=100,
        eval_strategy="steps",
        eval_steps=config.hyperparameters.eval_step,
        load_best_model_at_end=True,
        # metric_for_best_model="eval_hit_ratio",  
        # greater_is_better=True,
        logging_steps=1,
        output_dir=output_path,
        report_to = "wandb",
        run_name = run_name,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        remove_unused_columns=False,
        gradient_checkpointing_kwargs={'use_reentrant': True}, 
        ddp_find_unused_parameters=False,
    )

    trainer = importlib.import_module(f'trainer.{config.method_name}_trainer')
    trainer_name = config.method_name.upper() + "Trainer"
    trainer_class = getattr(trainer, trainer_name)
    xpo_trainer = trainer_class(
        base_model,
        reference_model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        # eval_dataset_generate = val_data_generate,
        tokenizer=tokenizer,
        max_prompt_length=config.hyperparameters.cutoff_len,
        max_length=config.hyperparameters.cutoff_len,
        config=config,
        callbacks=[CustomCallback()]
    )


    xpo_trainer.train()

    output_path_moreinfo = os.path.join(output_path, "final_checkpoint_moreinfo")
    xpo_trainer.save_model(output_path_moreinfo)

    output_path = os.path.join(output_path, "final_checkpoint")
    xpo_trainer.model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    log_separator("Training Complete")

if __name__ == "__main__":
    fire.Fire(train)