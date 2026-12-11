from .config import TEST_ROWS, BF_16_ENABLED
from .preprocess import tokenize_and_align_labels
from .training import compute_metrics
from transformers import TrainingArguments, AutoModelForTokenClassification, AutoTokenizer, Trainer, DataCollatorForTokenClassification
import torch
import json

test_trainer_args = TrainingArguments(
    output_dir="./tmp_eval",
    per_device_eval_batch_size=64,
    bf16=BF_16_ENABLED,
    dataloader_num_workers=0,
    report_to="none"
)

@torch.inference_mode()
def test_model(dataset, model_paths: list[str]):
    test_subset = dataset["test"].shuffle(seed=42).select(range(TEST_ROWS))
    results = {}

    for model_path in model_paths:
        print(f"Testing {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

        tokenized_test_data = test_subset.map(
            tokenize_and_align_labels,
            batched=True,
            load_from_cache_file=False,
            remove_columns=["text", "is_citation"],
            fn_kwargs={"use_tokenizer": tokenizer}
        )

        model = AutoModelForTokenClassification.from_pretrained(model_path)

        trainer = Trainer(
            model=model,
            args=test_trainer_args,
            processing_class=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics
        )

        results[model_path] = trainer.evaluate(eval_dataset=tokenized_test_data, metric_key_prefix="test")

    for model, result in results.items():
        print(f"{model}: {json.dumps(result, indent=2)}")