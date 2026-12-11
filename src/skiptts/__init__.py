# from .download_s2orc import download_all_s2orc_shards
import os
from .config import LOAD_DATASET_LOCALLY
from .selection import create_hf_dataset, DATASET_NAME
# from .training import train
from .test import test_model
from .skiptts import test_citation_model, read_pdf

from datasets import DatasetDict, load_dataset

def get_dataset(load_locally = LOAD_DATASET_LOCALLY, local_name = DATASET_NAME) -> DatasetDict:
    if load_locally:
        if os.path.isdir(local_name) == False:
            create_hf_dataset()
        return DatasetDict.load_from_disk(local_name)
    else:
        return load_dataset("ioSquishy/s2orc-inline-citation-mask")
    
def main() -> None:
    test_model(dataset=get_dataset(), model_paths=[
        "./models/distilbert-160k-citations",
        "./models/distilroberta-160k-citations",
        "./models/ettin-32m-160k-citations",
        "./models/roberta-160k-citations",
        "./models/scibert-160k-citations"
    ])
    # test_citation_model()
    # read_pdf("./examples/report.pdf")