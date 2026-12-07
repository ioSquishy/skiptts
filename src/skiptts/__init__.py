# from .download_s2orc import download_all_s2orc_shards
import os
from .download_s2orc import DOWNLOAD_DIR
from .selection import create_hf_dataset, DATASET_NAME
from .training import train
from .test import test_model

from datasets import DatasetDict, load_dataset

LOAD_DATASET_LOCALLY = True

class DatasetLoader:
    def __init__(self):
        self.dataset = None

    def get_dataset(self) -> DatasetDict:
        if self.dataset != None: 
            return self.dataset
        
        if LOAD_DATASET_LOCALLY:
            if os.path.isdir(DATASET_NAME) == False:
                create_hf_dataset()
            self.dataset = DatasetDict.load_from_disk(DATASET_NAME)
        else:
            self.dataset = load_dataset("ioSquishy/s2orc-inline-citation-mask")

        return self.dataset

dataset_loader = DatasetLoader()
    
def main() -> None:
    print("Dataset Loaded")
    test_model(dataset=dataset_loader.get_dataset())