from .config import TEST_MODEL_PATH, TEST_ROWS
from .preprocess import tokenize_and_align_labels, tokenizer, data_collator
from .training import compute_metrics
from transformers import TrainingArguments, AutoModelForTokenClassification, Trainer

test_trainer_args = TrainingArguments(
    output_dir="./tmp_eval",
    per_device_eval_batch_size=64,
    bf16=True,
    dataloader_num_workers=0,
    report_to="none"
)

def test_model(dataset):
    test_subset = dataset["test"].shuffle(seed=42).select(range(TEST_ROWS))

    tokenized_test_data = test_subset.map(
        tokenize_and_align_labels,
        batched=True,
        load_from_cache_file=False,
        remove_columns=["text", "is_citation"]
    )

    model = AutoModelForTokenClassification.from_pretrained(TEST_MODEL_PATH)

    trainer = Trainer(
        model=model,
        args=test_trainer_args,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    results = trainer.evaluate(eval_dataset=tokenized_test_data, metric_key_prefix="test")
    print(results)