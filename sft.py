import os
import torch
import re
import wandb
from datetime import datetime
from omegaconf import OmegaConf

from utils.logger import setup_logging, log_separator
from utils.dist import is_main_process
from utils.transformers_custom import CustomCallback

from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments,BitsAndBytesConfig
from datasets import load_dataset
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import AutoPeftModelForCausalLM, LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from transformers import LlamaForCausalLM, LlamaTokenizer

from accelerate import Accelerator

from Prompt import Prompt

import torch
import bitsandbytes as bnb
import fire


def train(
    # path
    output_dir="",
    resume_from_checkpoint: str = None,  # either training 
    config_path: str = "",
):
    config = OmegaConf.load(config_path)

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

    logging_dir = os.path.join(output_path, "logs")
    os.makedirs(logging_dir, exist_ok=True)  
    
    config_filename = os.path.join(logging_dir, f"training_config.yaml")
    OmegaConf.save(config, config_filename)

    log_filename = os.path.join(logging_dir, f"training_{current_time}.log")

    setup_logging(log_filename, use_loggerwriter = False, config=config)

    log_separator("Starting Training")

    os.environ['WANDB_PROJECT'] = config.wandb.wandb_project
    def convert_dict_to_prompt(d:dict):
        t = Prompt(config.dataset.prompt)
        d["historyList"] = d["historyList"].split("::") if isinstance(d["historyList"], str) else d["historyList"]
        t.historyList = d["historyList"]
        t.itemList = d["itemList"]
        t.trueSelection = d["trueSelection"]
        return t

    def process_data(data_point):
        t = convert_dict_to_prompt(data_point)
        prompt = str(t)
        target = data_point["trueSelection"]
        dic = {
            "prompt": prompt,
            "completion": target
        }
        return dic

    
    data_files = {
        "train": os.path.join(config.dataset.path, f"{config.dataset.name}-train.json"),
        "validation": os.path.join(config.dataset.path, f"{config.dataset.name}-val.json"),
    }
    
    data = load_dataset("json", data_files=data_files)

    train_data = data["train"].shuffle(seed=42).map(process_data)
    train_data = train_data.remove_columns(data["train"].column_names)
    print(train_data)
    # print(train_data[0])

    val_data = data["validation"].shuffle(seed=42).map(process_data)

    # test_data = data["test"].map(process_data)
    # val_data = val_data.remove_columns(data["validation"].column_names)
    # print(train_data.column_names)

    bnb_config = BitsAndBytesConfig(
        # load_in_8bit=True,
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )

    device_index = Accelerator().process_index
    device_map = {"": device_index}

    base_model = LlamaForCausalLM.from_pretrained(config.llm_model, device_map=device_map, \
                                                  quantization_config=bnb_config)
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)

    if "Llama-2" in config.llm_model:
        tokenizer = LlamaTokenizer.from_pretrained(config.llm_model)
        tokenizer.pad_token_id = (0)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.llm_model)
    # tokenizer.pad_token = tokenizer.eos_token
    # tokenizer.padding_side = "right"  

    tokenizer.padding_side = "left"  # Fix weird overflow issue with fp16 training

    # Change the LORA hyperparameters accordingly to fit your use case
    peft_config = LoraConfig(
        inference_mode=False,
        r=8,
        lora_alpha=32,
        target_modules=['k_proj', 'v_proj', 'q_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        lora_dropout=0.1,
        task_type="CAUSAL_LM",
    )

    base_model = get_peft_model(base_model, peft_config)

    def formatting_prompts_func(example):
        output_texts = []
        for i in range(len(example['prompt'])):
            text = f"{example['prompt'][i]}{example['completion'][i]}{tokenizer.eos_token}"
            output_texts.append(text)
        return output_texts
    
    response_template = "Answer:"
    collator = DataCollatorForCompletionOnlyLM(tokenizer.encode(response_template, add_special_tokens = False)[1:], tokenizer=tokenizer)

    run_name = f"{config.wandb.wandb_name}_{config.dataset.name}_{config.llm_model.split('/')[-1]}_{current_time}"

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
        load_best_model_at_end=True,
        eval_strategy="steps",
        eval_steps=config.hyperparameters.eval_step,
        logging_steps=1,
        output_dir=output_path,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        # warmup_ratio=0.05,
        warmup_ratio=0.01, # for steam
        report_to="wandb",
        run_name=run_name,
        logging_dir=logging_dir,
        gradient_checkpointing_kwargs={'use_reentrant': True}, 
        save_only_model=True,
        ddp_find_unused_parameters=False, # should set to False becuase there are no unused parameters in the forward process
    )

    trainer = SFTTrainer(
        base_model,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=collator,
        tokenizer=tokenizer,
        max_seq_length=config.hyperparameters.cutoff_len,
        formatting_func=formatting_prompts_func,
        args=training_args,
        callbacks=[CustomCallback()]
    )

    trainer.train() 

    output_path_moreinfo = os.path.join(output_path, "final_checkpoint_moreinfo")
    trainer.save_model(output_path_moreinfo)

    output_path = os.path.join(output_path, "final_checkpoint")
    trainer.model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    log_separator("Training Complete")

if __name__ == "__main__":
    fire.Fire(train)