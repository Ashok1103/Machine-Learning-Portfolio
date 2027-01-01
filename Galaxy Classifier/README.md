# Galaxy Morphology Classifier
 
Classifies galaxy morphology from DECam Legacy Survey imaging using a fine-tuned ResNet-18.
Three classes: **Smooth / Elliptical**, **Spiral**, and **Edge-on / Disturbed**.
 
**[Live demo](https://ashok1103-galaxy-morphology-classifier.hf.space)** (Hugging Face Spaces)
 
---
 
## Results
 
| Model | Parameters | Test Accuracy |
|---|---|---|
| NumPy MLP (from scratch) | 1,082,115 | 75.8% |
| Custom CNN (PyTorch) | 422,179 | 87.41% ± 0.39% |
| ResNet-18 fine-tuned | 11,178,051 | **89.78% ± 0.39%** |
 
Accuracy is reported as mean ± standard deviation across 3 fixed-seed training runs
(seeds 0, 1, 2), rather than a single run, since a single unseeded run can vary by close
to a percentage point. The confusion matrix and Grad-CAM figures below are from the
seed 0 run specifically (90.23% test accuracy for ResNet-18, 87.22% for the custom CNN),
which is also the checkpoint behind the live demos.
 
The custom CNN beats the MLP by roughly 11.6 points with fewer parameters. The gain comes
entirely from conv layers detecting spatial structure (disk geometry, asymmetry) that a
flattened pixel input cannot capture.
 
![ResNet-18 confusion matrix](results/resnet_confusion.png)
 
---
 
## Experiment tracking
 
Training runs are tracked with MLflow (experiment `galaxy-morphology`, run `resnet18-two-stage`).
Each run records hyperparameters, per-epoch train and validation loss and accuracy for both
fine-tuning stages, the final test accuracy, and the trained model (`resnet18_finetuned`).
 
Stage 1 (head warm-up) logs steps 0 to 4 and stage 2 (fine-tuning) continues from step 5 to 30,
so the two stages sit on one continuous epoch axis.
 
![MLflow metrics](results/mlflow/mlflow_metrics.png)
 
![MLflow parameters](results/mlflow/mlflow_params.png)
 
![MLflow runs table](results/mlflow/mlflow_runs_table.png)
 
The `mlruns/` folder and `mlflow.db` are not committed. Running the training notebook creates
them locally. To browse the runs:
 
```bash
cd notebooks
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 8080
```
 
Then open `http://127.0.0.1:8080` and select the `galaxy-morphology` experiment.
 
---
 
## Grad-CAM
 
![Grad-CAM correct](results/gradcam_correct.png)
 
The model attends to physically meaningful features. For spiral galaxies it responds to
disk extent and asymmetry rather than just the central bulge. For merging systems it
detects dual nuclei. Misclassified edge-on galaxies show the model attending to the round
brightness envelope of a projected disk, which is geometrically similar to a smooth
elliptical. This is a real astrophysical degeneracy, not a model failure.
 
![Grad-CAM misclassified](results/gradcam_wrong.png)
 
---
 
## Dataset
 
[Galaxy10 DECals](https://zenodo.org/records/10845026): 17,736 images at 256x256 from
the DECam Legacy Survey, originally labelled across 10 morphological classes.
 
Remapped to 3 classes:
 
| Class | Original labels | Count |
|---|---|---|
| Smooth / Elliptical | Round smooth, In-between smooth, Cigar smooth | 5,006 |
| Spiral | Barred spiral, Unbarred tight/loose spiral | 6,500 |
| Edge-on / Disturbed | Disturbed, Merging, Edge-on (with/without bulge) | 6,230 |
 
Split: 70% train / 15% val / 15% test, stratified.
 
---
 
## How it works
 
**Phase 1 - NumPy MLP** (`notebooks/numpy_mlp.ipynb`)
 
Three-layer network (4096 -> 256 -> 128 -> 3) built from scratch: forward pass, cross-entropy
loss, backpropagation, and mini-batch SGD. No PyTorch, no sklearn neural nets.
Images are flattened 64x64 grayscale arrays.
 
**Phase 2 - Custom CNN** (`notebooks/pytorch_cnn.ipynb`)
 
Four conv blocks (Conv -> BatchNorm -> ReLU -> MaxPool) with GlobalAveragePooling and a
two-layer FC head. Trained from scratch on 128x128 RGB images with random flips and
rotation augmentation.
 
**Phase 3 - ResNet-18 fine-tuning** (`notebooks/pytorch_cnn.ipynb`)
 
Two-stage fine-tuning: freeze backbone, warm up the new head for 5 epochs, then unfreeze
layer3 and layer4 and train at 3e-4 for 25 epochs. ImageNet normalisation. Both stages are
logged to MLflow.
 
**Phase 4 - Grad-CAM** (`notebooks/gradcam.ipynb`)
 
Gradient-weighted Class Activation Mapping hooked into resnet.layer4. Heatmaps generated
for correct predictions, misclassified examples, and the 6 most confident spiral predictions.
 
**Reproducibility check** (`notebooks/seeded_runs.py`)
 
Retrains both models across 3 fixed seeds to confirm the reported accuracy is stable rather
than a single lucky (or unlucky) run. Results logged to MLflow and saved to
`results/seeded_runs.json`.
 
---
 
## Project structure
 
```
Galaxy Classifier/
├── notebooks/
│   ├── eda.ipynb
│   ├── numpy_mlp.ipynb
│   ├── pytorch_cnn.ipynb
│   ├── gradcam.ipynb
│   └── seeded_runs.py
├── checkpoints/
├── results/
│   └── mlflow/
├── data/
├── app.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```
 
`data/`, `mlruns/` and `mlflow.db` are local only and not committed.
 
---
 
## Run locally
 
```bash
git clone https://github.com/Ashok1103/Machine-Learning-Portfolio
cd "Machine-Learning-Portfolio/Galaxy Classifier"
pip install torch torchvision gradio pillow matplotlib scikit-learn h5py seaborn mlflow
```
 
Download [Galaxy10_DECals.h5](https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5)
into a `data/` folder, then run the notebooks in order.
 
To run the demo locally:
 
```bash
python app.py
```
 
---
 
## Run with Docker
 
Pull and run the inference app without cloning the repo or installing anything:
 
```bash
docker pull ashok2616/galaxy-classifier:v2
docker run -p 7860:7860 ashok2616/galaxy-classifier:v2
```
 
Then open http://localhost:7860 in your browser.
 
The image ships with the trained ResNet-18 weights and all dependencies. No GPU required.
 
---
 
## Deployed on Google Cloud Run
 
Live demo: https://galaxy-classifier-175361833252.us-central1.run.app
 
The same Docker image above is pushed to Google Artifact Registry and deployed as a
serverless Cloud Run service (1 vCPU, 2 GiB memory, scales to zero when idle, capped at
a single instance). Since it scales to zero, the first request after a period of
inactivity takes 20 to 40 seconds to cold start while the container spins up, loads
PyTorch, and loads the model weights. Requests after that are fast.
 
Note: this deployment may be taken down between uses to avoid unnecessary cost, so if
the link above is unresponsive, the Hugging Face Spaces demo at the top of this README
is the always-on fallback.
 
---
 
## Background
 
The three-class grouping reflects real morphological distinctions in extragalactic astronomy.
Smooth ellipticals have steep de Vaucouleurs brightness profiles and old stellar populations.
Spirals have shallower exponential disk profiles with active star formation in the arms.
Edge-on galaxies are a genuinely hard case. A disk galaxy seen edge-on (high inclination)
projects onto the sky as a thin, centrally bright light distribution. At this resolution
the round brightness envelope can look similar to a smooth galaxy, and the Grad-CAM
heatmaps show the model attending to that envelope in the misclassified cases. Most errors
involve the Edge-on / Disturbed class, which the model confuses with spirals more often
than with smooth galaxies.
 
---
 
## Stack
 
Python, PyTorch, torchvision, NumPy, scikit-learn, MLflow, Gradio, Hugging Face Spaces,
Google Cloud Run, Google Artifact Registry, Matplotlib, Docker
 
---
 
*Ashok Kumar Ramu - Physics & Astronomy, University of Waterloo*
