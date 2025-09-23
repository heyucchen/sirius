import pandas as pd
import json
from tqdm import tqdm
import sys
import os
import importlib

import fire

def prepare_sft_data(
    data_name = "",
    data_dir = "",
    cans_num = 20
    ):

    splits = ["train", "val", "test"]

    data_processor = importlib.import_module(f"{data_name}_data")
    data_processor_name = data_name.capitalize() + "Data"
    processor_class = getattr(data_processor, data_processor_name)

    for split in splits:
        sft_data = processor_class(data_dir=data_dir, stage=split, cans_num=cans_num)
        dic_lis = []
        for i in tqdm(range(len(sft_data)), file=sys.__stdout__):
            dic = {
                "historyList": sft_data[i]["seq_name"],
                "itemList": sft_data[i]["cans_name"],
                "trueSelection": sft_data[i]["next_item_name"],
            }
            dic_lis.append(dic)
        

        os.makedirs(f"data/{data_name}-sft-cans{cans_num}", exist_ok=True)
        with open(f"data/{data_name}-sft-cans{cans_num}/{data_name}-{split}.json", "w") as f:
            json.dump(dic_lis, f, indent=4)


if __name__ == "__main__":
    fire.Fire(prepare_sft_data)