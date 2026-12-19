"""
Count how many SciCite examples exceed 128 tokens, per split.

This doesn't use the saved tokenized dataset in data/tokenized, since that
one was already truncated and padded to 128 at preprocessing time, so the
real lengths are gone. We reload the raw dataset and tokenize without
truncation just to measure lengths.
"""

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128


def main():
    dataset = load_dataset("allenai/scicite", revision="refs/convert/parquet")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    for split_name in ["train", "validation", "test"]:
        split = dataset[split_name]
        lengths = [len(tokenizer(ex["string"])["input_ids"]) for ex in split]

        total = len(lengths)
        over_128 = sum(1 for l in lengths if l > MAX_LENGTH)
        pct = 100 * over_128 / total

        print(f"{split_name}: {over_128} / {total} examples exceed {MAX_LENGTH} tokens ({pct:.2f}%)")
        print(f"  max length in split: {max(lengths)}")


if __name__ == "__main__":
    main()