"""
Compare the 128-token models against the 256-token models.

Two comparisons:
1. Full test set (1859 examples), where we expect little difference since
   most examples are already under 128 tokens.
2. The long-sentence subset only (examples that exceed 128 raw tokens),
   which is where a real difference, if any, should actually show up.

We reload the raw test set once and tokenize it twice, at 128 and at 256,
so each model sees input processed the way it was trained.
"""

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
SEEDS = [42, 123, 2024]
LABEL_NAMES = ["method", "background", "result"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


def tokenize_split(tokenizer, texts, max_length):
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def run_inference(model, input_ids, attention_mask, batch_size=32):
    model.to(device)
    model.eval()
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(input_ids), batch_size):
            batch_ids = input_ids[i:i + batch_size].to(device)
            batch_mask = attention_mask[i:i + batch_size].to(device)
            logits = model(input_ids=batch_ids, attention_mask=batch_mask).logits
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)

    return np.array(all_preds)


def main():
    print("Loading raw test set...")
    dataset = load_dataset("allenai/scicite", revision="refs/convert/parquet")
    test_set = dataset["test"]

    texts = [str(t) for t in test_set["string"]]  # force plain python strings, not the dataset's native column type
    labels = np.array(test_set["label"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # find which examples exceed 128 raw tokens, this is the long subset
    raw_lengths = [len(tokenizer(t)["input_ids"]) for t in texts]
    long_indices = [i for i, l in enumerate(raw_lengths) if l > 128]
    print(f"Long subset: {len(long_indices)} / {len(texts)} test examples exceed 128 tokens\n")

    configs = {
        128: "models/lr2e-5_bs16_seed{seed}/final",
        256: "models/lr2e-5_bs16_seed{seed}_ml256/final",
    }

    results = {128: {"full": [], "long": []}, 256: {"full": [], "long": []}}

    for max_length, path_template in configs.items():
        input_ids, attention_mask = tokenize_split(tokenizer, texts, max_length)

        for seed in SEEDS:
            model_dir = path_template.format(seed=seed)
            print(f"Evaluating max_length={max_length}, seed={seed}, model: {model_dir}")
            model = AutoModelForSequenceClassification.from_pretrained(model_dir)

            preds = run_inference(model, input_ids, attention_mask)

            full_acc = (preds == labels).mean()
            long_correct = (preds[long_indices] == labels[long_indices]).sum()
            long_total = len(long_indices)

            print(f"  full test accuracy: {full_acc:.4f}")
            print(f"  long subset: {long_correct}/{long_total} correct ({100 * long_correct / long_total:.1f}%)")

            results[max_length]["full"].append(full_acc)
            results[max_length]["long"].append(long_correct / long_total)

    print("\n=== Summary ===")
    for max_length in [128, 256]:
        full_accs = np.array(results[max_length]["full"])
        long_accs = np.array(results[max_length]["long"])
        print(f"\nmax_length={max_length}")
        print(f"  full test accuracy: {full_accs.mean():.4f} +/- {full_accs.std():.4f}")
        print(f"  long subset accuracy: {long_accs.mean():.4f} +/- {long_accs.std():.4f} "
              f"(n={len(long_indices)} examples)")


if __name__ == "__main__":
    main()