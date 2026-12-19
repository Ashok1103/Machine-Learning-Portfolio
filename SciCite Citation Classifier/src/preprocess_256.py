"""
Same as preprocess.py, but tokenizes at max_length 256 instead of 128.

Saved to a separate folder so the original 128-token dataset stays
untouched, we need both versions to compare them fairly.
"""

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
OUTPUT_DIR = "data/tokenized_256"


def main():
    print("Loading SciCite dataset...")
    dataset = load_dataset("allenai/scicite", revision="refs/convert/parquet")

    label_names = dataset["train"].features["label"].names
    print(f"Classes: {label_names}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_batch(batch):
        return tokenizer(
            batch["string"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    print("Tokenizing at max_length=256...")
    tokenized = dataset.map(tokenize_batch, batched=True)

    keep_cols = ["input_ids", "attention_mask", "label"]
    drop_cols = [c for c in tokenized["train"].column_names if c not in keep_cols]
    tokenized = tokenized.remove_columns(drop_cols)

    tokenized.set_format("torch")

    print(f"Saving tokenized dataset to {OUTPUT_DIR}")
    tokenized.save_to_disk(OUTPUT_DIR)

    print("Done.")


if __name__ == "__main__":
    main()