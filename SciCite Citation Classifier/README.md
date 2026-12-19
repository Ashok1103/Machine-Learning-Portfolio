## SciCite Citation Intent Classifier
`NLP · Transformers · HuggingFace · DistilBERT · Fine-tuning · MLflow · Gradio`

Fine-tuned DistilBERT to classify why a sentence cites another paper (background, method, or result), the first NLP project in this portfolio alongside existing computer vision and tabular work. Built end-to-end: data loading, fine-tuning with hyperparameter tracking, evaluation, and a deployed inference app.

* Fine-tuned `distilbert-base-uncased` on SciCite (8,194 train / 916 val / 1,859 test), using HuggingFace `transformers` and `datasets`
* Ran 3 training configurations varying learning rate and batch size (best: lr2e-5, batch size 16), then reran that config across 3 seeds to report results as mean ± standard deviation rather than a single run, tracked with MLflow throughout
* Evaluated on the held-out test set: 85.5% ± 0.1% accuracy (mean ± std over 3 seeds), with per-class precision, recall, and F1 computed via scikit-learn
* Confusion matrix shows `background` is the main point of confusion for both other classes, consistent with it sitting conceptually between method description and result statement
* Found and documented a real truncation limitation: sentences over 128 tokens get silently cut off, which can remove the actual citation context, the deployed app now checks for this and warns the user when it happens
* Deployed as a Gradio app on Hugging Face Spaces (ZeroGPU hardware)

### Results

Reported as mean ± standard deviation over 3 random seeds (42, 123, 2024), same fixed train/val/test split for all runs. The configuration was selected using validation accuracy; the test set was touched only after that selection, so these numbers are not inflated by test-set tuning.

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| method | 0.888 ± 0.003 | 0.812 ± 0.003 | 0.848 ± 0.002 | 604 |
| background | 0.880 ± 0.001 | 0.873 ± 0.002 | 0.876 ± 0.000 | 996 |
| result | 0.719 ± 0.003 | 0.884 ± 0.008 | 0.793 ± 0.005 | 259 |
| **accuracy** | | | **0.855 ± 0.001** | 1,859 |

Macro F1: 0.839 ± 0.001

![Confusion Matrix](results/confusion_matrix.png)

### Does a longer max_length help on long sentences?

Only 1.5 to 1.9% of each split exceeds the 128-token limit (123/8,194 train, 17/916 val, 31/1,859 test). We retrained the same configuration at max_length 256 with the same 3 seeds, then compared both on the full test set and specifically on the 31 test examples that exceed 128 tokens.

Full test accuracy was unchanged (85.46% ± 0.05% at 128 vs 85.39% ± 0.18% at 256). On the long-sentence subset, 128-token models averaged 22.67/31 correct (73.1% ± 1.5%) and 256-token models got 23/31 correct on every seed (74.2% ± 0.0%), a gap of under one example on average. With only 31 examples in this subset, a single misclassification shifts accuracy by 3 to 6 percentage points, so this difference isn't distinguishable from noise. We did not find a clear benefit from the longer context window, so the deployed model stays at 128 tokens, and the truncation warning in the app remains as the honest way to flag affected predictions rather than silently extending the window based on an inconclusive result.

### Limitations

The model only works as intended on sentences that actually contain a citation. Results above come from a single fixed train/val/test split, varied only by training seed, we have not tested sensitivity to a different split. The long-sentence comparison used only 31 test examples, too small a sample to detect anything short of a large effect.

### How to run locally

```bash
pip install -r requirements.txt
python src/preprocess.py   # downloads and tokenizes SciCite at max_length 128
python src/train.py        # fine-tunes DistilBERT, best config across 3 seeds, tracked in MLflow
python src/evaluate.py     # test set evaluation across seeds, saves averaged confusion matrix and report
python app.py              # launches the Gradio app locally
```

Optional, reproduces the 128 vs 256 token length comparison:

```bash
python src/check_long_sentences.py       # counts examples exceeding 128 tokens per split
python src/preprocess_256.py             # tokenizes SciCite at max_length 256
python src/train_256.py                  # trains the same config at 256, same 3 seeds
python src/evaluate_256_comparison.py    # compares 128 vs 256 on full test set and long-sentence subset
```

### Stack

* **NLP/Transformers:** HuggingFace `transformers`, `datasets`, DistilBERT, tokenization
* **Training:** PyTorch, HuggingFace `Trainer`, MLflow experiment tracking
* **Evaluation:** scikit-learn (classification report, confusion matrix), matplotlib, seaborn
* **Deployment:** Gradio, Hugging Face Spaces

[View Project](https://github.com/Ashok1103/Machine-Learning-Portfolio/blob/main/SciCite%20Citation%20Classifier) | [Live Demo](https://huggingface.co/spaces/Ashok1103/scicite-citation-classifier)
