from .download_s2orc import download_all_s2orc_shards, S2ORC_DOWNLOAD_DIR
from .config import *
from transformers import enable_full_determinism
if ENABLE_FULL_DETERMINISM:
    enable_full_determinism(42)

import os
import gc
import torch
from .config import LOAD_DATASET_LOCALLY, LOAD_DATASET_ITERATIVELY
from .selection import create_hf_dataset, DATASET_NAME
from .training import train_model, create_training_args, create_output_dir_prefix
from .test import test_models
from .skiptts import read_text, read_pdf

from datasets import Dataset, DatasetDict, load_dataset
import questionary
from sys import exit
import glob

def _iter_hf_samples(dataset_name: str, split_name: str, num_rows: int):
    split = load_dataset(dataset_name, split=split_name, streaming=True)
    yield from split.take(num_rows)

class DatasetLoader:
    def __init__(self):
        self.dataset = None

    def get_dataset(
        self,
        split_sizes: dict[str, int] | None = None,
    ) -> DatasetDict:
        if self.dataset is not None and (LOAD_DATASET_LOCALLY or not LOAD_DATASET_ITERATIVELY):
            return self.dataset
        
        if LOAD_DATASET_LOCALLY:
            if os.path.isdir(DATASET_NAME) == False:
                exit("ERROR: Local dataset directory not found. Consider disabling LOAD_DATASET_LOCALLY in config.")
            self.dataset = DatasetDict.load_from_disk(DATASET_NAME)
        elif LOAD_DATASET_ITERATIVELY:
            if split_sizes is None:
                raise ValueError("split_sizes is required when loading the Hugging Face dataset iteratively.")
            dataset = DatasetDict({
                split_name: Dataset.from_generator(
                    _iter_hf_samples,
                    gen_kwargs={
                        "dataset_name": f"ioSquishy/{DATASET_NAME}",
                        "split_name": split_name,
                        "num_rows": num_rows,
                    },
                )
                for split_name, num_rows in split_sizes.items()
            })
            for split_name, num_rows in split_sizes.items():
                if len(dataset[split_name]) < num_rows:
                    raise ValueError(
                        f"The '{split_name}' split contains fewer than the requested {num_rows} samples."
                    )
            return dataset
        else:
            self.dataset = load_dataset(f"ioSquishy/{DATASET_NAME}")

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
    dataset = dataset_loader.get_dataset(
        split_sizes={"train": num_rows, "validation": VALIDATION_ROWS}
    )
    for model in which_models:
        output_dir_prefix = create_output_dir_prefix(model, num_rows, learning_rate, batch_size)
        training_args = create_training_args(output_dir_prefix, learning_rate, batch_size)
        train_model(dataset, num_rows, model, custom_training_args=training_args)
        gc.collect()
        torch.cuda.empty_cache()

def test_flow():
    models = glob.glob("./models/*/")
    which_models = questionary.checkbox("Which models would you like to test?", models).ask()
    num_rows = (int)(questionary.select(
        "How many rows would you like to test on?",
        choices=[str(rows) for rows in TEST_ROWS],
    ).ask())
    dataset = dataset_loader.get_dataset(split_sizes={"test": num_rows})
    test_models(dataset, num_rows, which_models)

def skiptts_flow():
    text_or_pdf = questionary.select("Would you like to read an input text or PDF?", ["Text", "PDF (WIP)"]).ask()
    models = glob.glob("./models/*/")
    citation_model = questionary.select("Which model would you like to test?", models).ask()
    threshold = -1
    while threshold < 0 or threshold > 1:
        threshold = (float)(questionary.text("Enter probability threshold (0-1): ").ask())

    if text_or_pdf == "Text":
        text = questionary.text("Enter text to read:").ask()
        read_text(text, citation_model, threshold=threshold)
    else:
        path = questionary.path("Enter path to the PDF:").ask()
        if not path or os.path.isdir(path) == False:
            return
        read_pdf(path, citation_model, threshold=threshold)