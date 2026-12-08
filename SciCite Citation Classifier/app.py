"""
Gradio app for the SciCite citation intent classifier.

Takes a sentence that cites another paper and predicts whether it's a
background, method, or result citation, with a confidence score for
each class.
"""

import torch
import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "models/lr2e-5_bs16/final"
TOKENIZER_NAME = "distilbert-base-uncased"  # the tokenizer itself was never changed, so load the base one
LABEL_NAMES = ["method", "background", "result"]

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()


MAX_LENGTH = 128


def predict_citation(text):
    if not text.strip():
        return {}, ""

    # check the real length first, before truncating, so we know if anything got cut
    full_length = len(tokenizer(text)["input_ids"])
    truncated = full_length > MAX_LENGTH

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0]

    result = {LABEL_NAMES[i]: float(probs[i]) for i in range(len(LABEL_NAMES))}

    if truncated:
        warning = (
            f"Note: this sentence is {full_length} tokens long, but the model only reads the first "
            f"{MAX_LENGTH}. The prediction above is based on a cut-off version of your input, so it may "
            f"not reflect the full sentence, especially if the part that got cut off contains the citation "
            f"itself or its surrounding context."
        )
    else:
        warning = ""

    return result, warning


demo = gr.Interface(
    fn=predict_citation,
    inputs=gr.Textbox(
        lines=3,
        label="Citation sentence",
        placeholder="e.g. We follow the preprocessing pipeline described in Smith et al. (2020).",
    ),
    outputs=[
        gr.Label(num_top_classes=3, label="Predicted citation intent"),
        gr.Textbox(label="Truncation warning", visible=True),
    ],
    title="SciCite Citation Intent Classifier",
    description=(
        "Classifies a sentence that cites another paper as background, method, "
        "or result. Fine-tuned DistilBERT on the SciCite dataset, 86% test accuracy. "
        "Long sentences (over 128 tokens) get truncated before classification, "
        "a warning appears below the prediction if this happens to your input."
    ),
    examples=[
        ["We follow the preprocessing pipeline described in Smith et al. (2020)."],
        ["This supports earlier findings that X increases Y (Jones, 2018)."],
        ["Prior work has established the theoretical basis for this approach (Lee, 2015)."],
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
