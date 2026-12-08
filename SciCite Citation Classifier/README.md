## SciCite Citation Intent Classifier
`NLP · Transformers · HuggingFace · DistilBERT · Fine-tuning · MLflow · Gradio`

Fine-tuned DistilBERT to classify why a sentence cites another paper (background, method, or result), the first NLP project in this portfolio alongside existing computer vision and tabular work. Built end-to-end: data loading, fine-tuning with hyperparameter tracking, evaluation, and a deployed inference app.

* Fine-tuned `distilbert-base-uncased` on SciCite (8,194 train / 916 val / 1,859 test), using HuggingFace `transformers` and `datasets`
* Ran 3 training configurations varying learning rate and batch size, tracked with MLflow, best run reached 86.0% validation accuracy
* Evaluated on the held-out test set: 86% accuracy, with per-class precision, recall, and F1 computed via scikit-learn
* Confusion matrix shows `background` is the main point of confusion for both other classes, consistent with it sitting conceptually between method description and result statement
* Found and documented a real truncation limitation: sentences over 128 tokens get silently cut off, which can remove the actual citation context, the deployed app now checks for this and warns the user when it happens
* Deployed as a Gradio app on Hugging Face Spaces (ZeroGPU hardware)

### Results

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| method | 0.89 | 0.81 | 0.85 | 604 |
| background | 0.88 | 0.87 | 0.88 | 996 |
| result | 0.72 | 0.89 | 0.79 | 259 |
| **accuracy** | | | **0.86** | 1,859 |

![Confusion Matrix](results/confusion_matrix.png)

### Limitations

The model only works as intended on sentences that actually contain a citation, SciCite's task definition assumes one is present, so sentences without one get an unreliable prediction. Sentences longer than 128 tokens are truncated before classification, which can drop the part of the sentence that establishes citation intent, especially with long, fully expanded bibliographic citations. The deployed app surfaces a warning when this happens rather than silently returning a prediction based on cut-off input.

### How to run locally

```bash
pip install -r requirements.txt
python src/preprocess.py   # downloads and tokenizes SciCite
python src/train.py        # fine-tunes DistilBERT, 3 runs tracked in MLflow
python src/evaluate.py     # test set evaluation, saves confusion matrix and report
python app.py              # launches the Gradio app locally
```

### Stack

* **NLP/Transformers:** HuggingFace `transformers`, `datasets`, DistilBERT, tokenization
* **Training:** PyTorch, HuggingFace `Trainer`, MLflow experiment tracking
* **Evaluation:** scikit-learn (classification report, confusion matrix), matplotlib, seaborn
* **Deployment:** Gradio, Hugging Face Spaces

[View Project](https://github.com/Ashok1103/Machine-Learning-Portfolio/blob/main/SciCite%20Citation%20Classifier) | [Live Demo](https://huggingface.co/spaces/Ashok1103/scicite-citation-classifier)
