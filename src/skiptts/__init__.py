from .download_s2orc import download_all_s2orc_shards, S2ORC_DOWNLOAD_DIR
from .config import *
from transformers import enable_full_determinism
if ENABLE_FULL_DETERMINISM:
    enable_full_determinism(42)

import os
import gc
import torch
from .config import LOAD_DATASET_LOCALLY
from .selection import create_hf_dataset, DATASET_NAME
from .training import train_model, create_training_args, create_output_dir_prefix
from .test import test_models
from .skiptts import read_text, read_pdf

from datasets import DatasetDict, load_dataset
import questionary
from sys import exit
import glob

class DatasetLoader:
    def __init__(self):
        self.dataset = None

    def get_dataset(self, load_locally = LOAD_DATASET_LOCALLY, local_name = DATASET_NAME) -> DatasetDict:
        if self.dataset != None:
            return self.dataset
        
        if load_locally:
            if os.path.isdir(local_name) == False:
                exit("ERROR: Local dataset directory not found. Consider disabling LOAD_DATASET_LOCALLY in config.")
            self.dataset = DatasetDict.load_from_disk(local_name)
        else:
            self.dataset = load_dataset("ioSquishy/s2orc-inline-citation-mask")

        return self.dataset

dataset_loader = DatasetLoader()
    
def main() -> None:
    while True:
        answer = questionary.select("What would you like to do?", [
            "Download S2ORC Shards - Requires API Key",
            "Create s2orc-inline-citation-mask Dataset",
            "Train Models",
            "Test Models",
            "Test SkipTTS",
            "Quit",
        ]).ask()
        run_flow(answer)

def run_flow(answer):
    match answer:
        case "Download S2ORC Shards - Requires API Key":
            return download_all_s2orc_shards()
        case "Create s2orc-inline-citation-mask Dataset":
            return create_dataset_flow()
        case "Train Models":
            return train_flow()
        case "Test Models":
            return test_flow()
        case "Test SkipTTS":
            return skiptts_flow()
        case _:
            return exit()

def create_dataset_flow():
    if os.path.isdir(S2ORC_DOWNLOAD_DIR):
        create_hf_dataset()
    else:
        print(f"ERROR: S2ORC Download Directory '{S2ORC_DOWNLOAD_DIR}' not found.")

def train_flow():
    which_models = questionary.checkbox("Which models would you like to train?", MODEL_CHECKPOINTS).ask()
    num_rows = (int)(questionary.select("# of training rows:", choices=[str(rows) for rows in TRAIN_ROWS]).ask())
    learning_rate = (float)(questionary.select("Learning rate: ", choices=[str(opt) for opt in LEARNING_RATE_OPTS]).ask())
    batch_size = (int)(questionary.select("Batch size: ", choices=[str(opt) for opt in BATCH_SIZE_OPTS]).ask())
    for model in which_models:
        output_dir_prefix = create_output_dir_prefix(model, num_rows, learning_rate, batch_size)
        training_args = create_training_args(output_dir_prefix, learning_rate, batch_size)
        train_model(dataset_loader.get_dataset(), num_rows, model, custom_training_args=training_args)
        gc.collect()
        torch.cuda.empty_cache()

def test_flow():
    models = glob.glob("./models/*/")
    which_models = questionary.checkbox("Which models would you like to test?", models).ask()
    num_rows = (int)(questionary.select(
        "How many rows would you like to test on?",
        choices=[str(rows) for rows in TEST_ROWS],
    ).ask())
    test_models(dataset_loader.get_dataset(), num_rows, which_models)

def skiptts_flow():
    text_or_pdf = questionary.select("Would you like to read an input text or PDF?", ["Text", "PDF"]).ask()
    threshold = -1
    while threshold < 0 or threshold > 1:
        threshold = (float)(questionary.text("Enter probability threshold (0-1): ").ask())

    if text_or_pdf == "Text":
        text = questionary.text("Enter text to read:").ask()
        read_text(text, threshold=threshold)
    else:
        path = questionary.path("Enter path to the PDF:").ask()
        if not path or os.path.isdir(path) == False:
            return
        read_pdf(path, threshold=threshold)