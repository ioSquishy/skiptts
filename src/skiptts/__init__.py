# from .download_s2orc import download_all_s2orc_shards
import os
from .selection import create_hf_dataset, DATASET_NAME
from .training import train
from .test import test_model

from datasets import DatasetDict, load_dataset

LOAD_DATASET_LOCALLY = True

dataset = None
if LOAD_DATASET_LOCALLY:
    if os.path.isdir(DATASET_NAME) == False:
        create_hf_dataset([
            "s2orc_shards-2026-10-27/s2orc_v2_shard_000.gz",
            "s2orc_shards-2026-10-27/s2orc_v2_shard_047.gz",
            "s2orc_shards-2026-10-27/s2orc_v2_shard_094.gz",
            "s2orc_shards-2026-10-27/s2orc_v2_shard_141.gz",
            "s2orc_shards-2026-10-27/s2orc_v2_shard_188.gz",
            "s2orc_shards-2026-10-27/s2orc_v2_shard_235.gz",
            "s2orc_shards-2026-10-27/s2orc_v2_shard_282.gz",
            "s2orc_shards-2026-10-27/s2orc_v2_shard_329.gz",
        ])
    dataset = DatasetDict.load_from_disk(DATASET_NAME)
else:
    dataset = load_dataset("ioSquishy/s2orc-inline-citation-mask")

    
def main() -> None:
    print("Dataset Loaded")
    test_model(dataset=dataset)