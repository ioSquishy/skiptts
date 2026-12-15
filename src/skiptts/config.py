LOAD_DATASET_LOCALLY = False
LOAD_DATASET_ITERATIVELY = True
ENABLE_FULL_DETERMINISM = True # attempts to enable determinism as much as possible
ENABLE_TTS = False # whether to read text aloud or not ; needs to be False in Google Colab

# Hardware Optimization
USE_BF16 = True # enable on compatible hardware
USE_FP16 = False # enable on compatible hardware if BF16 is not compatible
USE_TF32 = False # enable on compatible hardware
EVAL_BATCH_SIZE = 64 # try lowering if you run out of VRAM (multiples of 8)
EVAL_ACCUMULATION_STEP_SIZE = 128 # try lowering if you run out of VRAM (multiples of 8)
NUM_PROCESSES = 8 # set to number of cores your CPU has (or lower)

# Models from Hugging Face
MODEL_CHECKPOINTS = [
    "jhu-clsp/ettin-encoder-17m",       # 8GB VRAM Needed for Training
    "jhu-clsp/ettin-encoder-32m",       # 8GB VRAM Needed for Training
    "distilbert/distilroberta-base",    # 8GB VRAM Needed for Training
    "distilbert/distilbert-base-cased", # 8GB VRAM Needed for Training
    "FacebookAI/roberta-base",          # 12GB VRAM Needed for Training
    "allenai/scibert_scivocab_cased"    # 12GB VRAM Needed for Training
    ]

# Training Hyperparameters
TRAIN_ROWS = [160_000, 320_000, 1_024_000, 2_048_000, 4_096_000] # should be a multiple of TRAINING_BATCH_SIZE
LEARNING_RATE_OPTS = [2e-5, 3e-5, 4e-5, 5e-5, 7e-5, 10e-5, 15e-5, 20e-5, 25e-5, 30e-5] # higher is better for small models
BATCH_SIZE_OPTS = [8, 16, 32, 64, 128]

# Testing Hyperparameters
TEST_ROWS = [10_000, 20_000, 50_000, 100_000]

# Misc
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_TRAIN_BATCH_SIZE = 32
VALIDATION_ROWS = 10_000

def get_model_name(checkpoint):
    return checkpoint.split('/')[1] if '/' in checkpoint else checkpoint