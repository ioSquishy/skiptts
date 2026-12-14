LOAD_DATASET_LOCALLY = True
ENABLE_FULL_DETERMINISM = True # attempts to enable determinism as much as possible
USE_BF16 = True # enable on compatible hardware
USE_FP16 = False # enable on compatible hardware if BF16 is not compatible
USE_TF32 = True # enable on compatible hardware
EVAL_BATCH_SIZE = 64 # set as high as you can within memory and throughput limits (multiples of 8)
EVAL_ACCUMULATION_STEP_SIZE = 128 # set as high as you can within memory and throughput limits (multiples of 8)
NUM_PROCESSES = 8 # set to number of cores your CPU has (or lower)

MODEL_CHECKPOINTS = [
    "jhu-clsp/ettin-encoder-17m",       # 8GB VRAM Needed
    "jhu-clsp/ettin-encoder-32m",       # 8GB VRAM Needed
    "distilbert/distilroberta-base",    # 9GB VRAM Needed
    "distilbert/distilbert-base-cased", # 7GB VRAM Needed
    "answerdotai/ModernBERT-base",      # 12GB VRAM Needed
    "FacebookAI/roberta-base",          # 12GB VRAM Needed
    "allenai/scibert_scivocab_cased"    # 12GB VRAM Needed
    ]

TRAIN_ROWS = [160_000, 320_000, 1_024_000] # should be a multiple of TRAINING_BATCH_SIZE
LEARNING_RATE_OPTS = [2e-5, 3e-5, 4e-5, 5e-5] # higher is better for small models
BATCH_SIZE_OPTS = [8, 16, 32, 64]

TEST_ROWS = [10_000, 20_000, 50_000, 100_000]

SKIP_TTS_MODEL_PATH = "./models/ettin-encoder-32m-1024000-citations"

DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_TRAIN_BATCH_SIZE = 32

def get_model_name(checkpoint):
    return checkpoint.split('/')[1] if '/' in checkpoint else checkpoint