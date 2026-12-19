"""
Train the same config (lr2e-5_bs16) and same 3 seeds, but on the 256-token
dataset, so we can compare 128 vs 256 fairly, same hyperparameters, only
max_length differs.
"""

import numpy as np
import mlflow
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed,
)

MODEL_NAME = "distilbert-base-uncased"
DATA_DIR = "data/tokenized_256"
NUM_LABELS = 3
OUTPUT_DIR = "models"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}


class MLflowEpochLogger(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = int(state.epoch) if state.epoch is not None else state.global_step
        for key in ["loss", "eval_loss", "eval_accuracy"]:
            if key in logs:
                mlflow.log_metric(key, logs[key], step=step)


def run_experiment(run_name, learning_rate, batch_size, seed, num_epochs=3):
    print(f"\n=== Running experiment: {run_name} (lr={learning_rate}, batch_size={batch_size}, seed={seed}) ===")

    set_seed(seed)

    dataset = load_from_disk(DATA_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
    model.to(device)

    training_args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/{run_name}",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        eval_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
        callbacks=[MLflowEpochLogger()],
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "model": MODEL_NAME,
            "seed": seed,
            "max_length": 256,
        })

        trainer.train()

        eval_results = trainer.evaluate()
        mlflow.log_metric("final_val_accuracy", eval_results["eval_accuracy"])

        trainer.save_model(f"{OUTPUT_DIR}/{run_name}/final")

    return eval_results["eval_accuracy"]


def main():
    mlflow.set_experiment("scicite-distilbert")

    best_config = {"learning_rate": 2e-5, "batch_size": 16}
    seeds = [42, 123, 2024]

    results = {}
    for seed in seeds:
        run_name = f"lr2e-5_bs16_seed{seed}_ml256"
        acc = run_experiment(run_name=run_name, seed=seed, **best_config)
        results[run_name] = acc

    print("\n=== Summary (max_length=256) ===")
    for name, acc in results.items():
        print(f"{name}: val accuracy = {acc:.4f}")

    accs = np.array(list(results.values()))
    print(f"\nMean val accuracy: {accs.mean():.4f}")
    print(f"Std val accuracy: {accs.std():.4f}")


if __name__ == "__main__":
    main()