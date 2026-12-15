import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForTokenClassification, TrainingArguments, Trainer
from datasets import DatasetDict

from .preprocess import tokenize_and_align_labels, get_tokenizer_and_collator
from .config import *

id2label = {1: "CITATION", 0: "BODY"}
label2id = {"CITATION": 1, "BODY": 0}

def create_output_dir_prefix(model_checkpoint, num_rows, learning_rate = DEFAULT_LEARNING_RATE, batch_size = DEFAULT_TRAIN_BATCH_SIZE):
    model_name = get_model_name(model_checkpoint)
    return f"{model_name}-{num_rows}-{learning_rate}-{batch_size}"

def create_training_args(output_dir_prefix: str,  learning_rate: float = DEFAULT_LEARNING_RATE, batch_size: int = DEFAULT_TRAIN_BATCH_SIZE):
    return TrainingArguments(
        output_dir= f"./checkpoints/{output_dir_prefix}-citations",

        # Optimization
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=0.06,

        # Batching & GPU performance
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        bf16=USE_BF16,
        fp16=USE_FP16,
        tf32=USE_TF32,

        # Evaluation & checkpointing
        eval_strategy="steps",
        eval_steps=0.1,
        save_strategy="steps",
        save_steps=0.1,
        eval_accumulation_steps=EVAL_ACCUMULATION_STEP_SIZE,
        num_train_epochs=1.0,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,

        # Logging
        logging_steps=0.02,
        report_to="none",

        # Reproducibility
        seed=42,
        data_seed=42,
    )

def train_model(dataset: DatasetDict, num_train_rows: int, model_checkpoint: str, custom_training_args: TrainingArguments | None = None):
    model = AutoModelForTokenClassification.from_pretrained(
        model_checkpoint,
        id2label=id2label,
        label2id=label2id,
    )
    tokenizer, data_collator = get_tokenizer_and_collator(model_checkpoint)

    train_subset = dataset["train"].shuffle(seed=42).select(range(num_train_rows))
    val_subset   = dataset["validation"].shuffle(seed=42).select(range(VALIDATION_ROWS))


    tokenized_train = train_subset.map(
        tokenize_and_align_labels,
        batched=True,
        num_proc=NUM_PROCESSES,
        remove_columns=["text", "is_citation"],
        fn_kwargs={"tokenizer": tokenizer}
    )

    tokenized_val = val_subset.map(
        tokenize_and_align_labels,
        batched=True,
        num_proc=NUM_PROCESSES,
        remove_columns=["text", "is_citation"],
        fn_kwargs={"tokenizer": tokenizer}
    )

    training_args = create_training_args(create_output_dir_prefix(model_checkpoint, num_train_rows)) if custom_training_args == None else custom_training_args
    output_dir_prefix = create_output_dir_prefix(model_checkpoint, num_train_rows, training_args.learning_rate, training_args.per_device_train_batch_size)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    print(f"Training {get_model_name(model_checkpoint)} on {num_train_rows} rows.")
    result = trainer.train()
    trainer.save_model(f"./models/{output_dir_prefix}-citations")
    trainer.save_metrics("train", result.metrics)
    print(f"Best F1: {trainer.state.best_metric:.4f} | Best Checkpoint: {trainer.state.best_model_checkpoint}")


def compute_metrics(eval_predictions):
    logits, labels = eval_predictions
    predictions = np.argmax(logits, axis=-1)

    valid_mask = labels != -100
    true_labels = labels[valid_mask]
    true_predictions = predictions[valid_mask]

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        true_predictions,
        average="binary",
        pos_label=1, # measures precision in predicting citations specifically. \
        # ^ otherwise, model can score highly just guessing non-citation since papers are mostly normal text
        zero_division=0
    )
    accuracy = accuracy_score(true_labels, true_predictions)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy
    }
