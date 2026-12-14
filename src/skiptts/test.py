from .config import EVAL_BATCH_SIZE, USE_BF16, USE_FP16, USE_TF32, NUM_PROCESSES, EVAL_ACCUMULATION_STEP_SIZE
from .preprocess import tokenize_and_align_labels, get_tokenizer_and_collator
from .training import compute_metrics
from transformers import TrainingArguments, AutoModelForTokenClassification, AutoTokenizer, Trainer, DataCollatorForTokenClassification
import torch
import json
import gc

test_trainer_args = TrainingArguments(
    output_dir="./tmp_eval",
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    eval_accumulation_steps=EVAL_ACCUMULATION_STEP_SIZE,
    bf16=USE_BF16,
    fp16=USE_FP16,
    tf32=USE_TF32,
    dataloader_num_workers=0,
    report_to="none",
    seed=42,
    data_seed=42,
)

@torch.inference_mode()
def test_models(dataset, num_test_rows: int, model_paths: list[str]):
    test_subset = dataset["test"].shuffle(seed=42).select(range(num_test_rows))
    results = {}

    for model_path in model_paths:
        print(f"Testing {model_path}")
        tokenizer, data_collator = get_tokenizer_and_collator(model_path)

        tokenized_test_data = test_subset.map(
            tokenize_and_align_labels,
            batched=True,
            num_proc=NUM_PROCESSES,
            remove_columns=["text", "is_citation"],
            fn_kwargs={"tokenizer": tokenizer}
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

        del trainer
        del model
        gc.collect()
        torch.cuda.empty_cache()

    for model, result in results.items():
        print(f"{model}: {json.dumps(result, indent=2)}")