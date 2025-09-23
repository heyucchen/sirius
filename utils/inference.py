import os
import logging
from datetime import datetime
from omegaconf import OmegaConf
import importlib

from utils.logger import setup_logging, log_separator
from utils.dist import is_main_process
from utils.transformers_custom import CustomCallback

from datasets import load_dataset
from transformers import LlamaForCausalLM, LlamaTokenizer, BitsAndBytesConfig, AutoTokenizer
from Prompt import *
import torch
from torch.utils.data import DataLoader
import transformers
from peft import PeftModel, prepare_model_for_kbit_training
from accelerate import Accelerator
import fire



def inference( 
        eval_batch_size: int = 0,
        resume_from_checkpoint: str = "",  
        compared_checkpoint: str = None,
        config: OmegaConf = None,
        eval_mode: str = "eval",
        json_output: str = None
               ):

    log_separator("Starting Evaluation")

    config.llm_model = config.llm_model
    compute_dtype = getattr(torch, "bfloat16")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=False,
        # load_in_8bit=True,
    )
    device_index = Accelerator().process_index
    device_map = {"": device_index}
    model = LlamaForCausalLM.from_pretrained(
        config.llm_model,
        device_map=device_map,
        quantization_config=bnb_config,
    )

    if resume_from_checkpoint != "":
        model = PeftModel.from_pretrained(model, resume_from_checkpoint)
    model.eval()

    if compared_checkpoint != None:
        compared_model = LlamaForCausalLM.from_pretrained(
            config.llm_model,
            device_map=device_map,
            quantization_config=bnb_config,
        )
        compared_model = PeftModel.from_pretrained(compared_model, compared_checkpoint)
        compared_model.eval()


    if "Llama-2" in config.llm_model:
        tokenizer = LlamaTokenizer.from_pretrained(config.llm_model)
        tokenizer.pad_token_id = (0)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.llm_model)
        
    tokenizer.padding_side = "left"
    

    
    def convert_dict_to_prompt(d:dict):
        t  = Prompt(prompt_path)
        d["historyList"] = d["historyList"].split("::") if isinstance(d["historyList"], str) else d["historyList"]
        t.historyList = d["historyList"]
        t.itemList = d["itemList"]
        t.trueSelection = d["trueSelection"]
        return t
    
    def generate_and_tokenize_prompt(data_point):
        t = convert_dict_to_prompt(data_point)
        prompt = str(t)
        dic = data_point
        dic["prompt"] = prompt[:-1]
        return dic
    

    prompt_path = "prompt.txt" if config.dataset.prompt=="" else config.dataset.prompt
    data_files = {
        "train": os.path.join(config.dataset.path, f"{config.dataset.name}-train.json"),
        "val": os.path.join(config.dataset.path, f"{config.dataset.name}-val.json"),
        "test": os.path.join(config.dataset.path, f"{config.dataset.name}-test.json"),
    }

    json_output_file = None
    if json_output is not None:
        json_output_file = {
            "train": os.path.join(json_output, f"{config.dataset.name}-train.json"),
            "val": os.path.join(json_output, f"{config.dataset.name}-val.json"),
            "test": os.path.join(json_output, f"{config.dataset.name}-test.json"),
        }
    print(json_output_file)

    data = load_dataset("json", data_files=data_files)
    data.cleanup_cache_files()
    logging.info(data)

    test_data = data["test"].map(generate_and_tokenize_prompt)
    print(test_data)
    
    if eval_mode == "eval":
        evaluate_module = importlib.import_module(f'utils.evaluate_batch')
        evaluate = getattr(evaluate_module, "evaluate")
        accuracy, valid_ratio = evaluate(model, tokenizer, test_data, batch_size=eval_batch_size)
        logging.info({"accuracy":accuracy, "valid_ratio":valid_ratio})
    elif eval_mode == "case_study":
        evaluate_module = importlib.import_module(f'utils.{eval_mode}')
        evaluate = getattr(evaluate_module, "evaluate")
    elif eval_mode == "compute_kl":
        evaluate_module = importlib.import_module(f'utils.{eval_mode}')
        evaluate = getattr(evaluate_module, "evaluate")
        kl = evaluate(model, compared_model, tokenizer, test_data, batch_size=eval_batch_size)
        logging.info({"KL":kl})
    elif eval_mode == "data_generate":
        evaluate_module = importlib.import_module(f'utils.{eval_mode}')
        evaluate = getattr(evaluate_module, "evaluate")
        evaluate(model, tokenizer, test_data, batch_size=eval_batch_size, result_json_file = json_output_file["test"])
        train_data = data["train"].map(generate_and_tokenize_prompt)
        val_data = data["val"].map(generate_and_tokenize_prompt)
        evaluate(model, tokenizer, train_data, batch_size=eval_batch_size, result_json_file = json_output_file["train"])
        evaluate(model, tokenizer, val_data, batch_size=eval_batch_size, result_json_file = json_output_file["val"])


    log_separator("Evaluation Complete")


if __name__ == "__main__":
    fire.Fire(inference)
