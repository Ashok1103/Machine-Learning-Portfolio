# Machine Learning Portfolio
Ashok Kumar Ramu | Physics and Astronomy, University of Waterloo
 
---
 
## About
 
I'm a Physics and Astronomy student at the University of Waterloo with hands-on industry experience in data analysis and machine learning through co-op. My background in computational physics gives me a strong foundation in numerical methods, statistical modelling, and writing clean, reproducible code, which I apply directly to ML problems.
 
This portfolio collects my applied machine learning projects. Each project includes notebooks, results, and documentation. Datasets are either linked externally or omitted where confidential.
 
---
 
## Projects
 
### 1. WatSPEED Enrollment Prediction
`Classification · Random Forest · Logistic Regression · Feature Engineering · Model Evaluation · K-Means Clustering`
 
Built an end-to-end ML pipeline to predict whether a professional learner will remain enrolled or drop out of a continuing education program. Completed as a final deliverable during my Market Research Analyst co-op at WatSPEED, University of Waterloo.
 
- Merged and cleaned enrollment data across 3 programs and multiple years
- Engineered features from raw job titles (491 unique values) using rule-based parsing
- Trained and compared Logistic Regression (baseline) and Random Forest (main model) with class imbalance handling
- Applied K-Means clustering to identify distinct learner segments
- Built modular `src/` pipeline separating preprocessing, training, and evaluation
 
**[View Project](https://github.com/Ashok1103/Machine-Learning-Portfolio/blob/main/WatSPEED%20Enrolment%20Prediction)**
 
---
 
### 2. Galaxy Morphology Classifier
`Deep Learning · Computer Vision · PyTorch · ResNet-18 · Grad-CAM · Gradio`
 
Trained a galaxy morphology classifier on 17,736 images from the DECam Legacy Survey, progressing from a NumPy MLP built from scratch to a fine-tuned ResNet-18 reaching 89.8% mean test accuracy over 3 seeds across three morphological classes: Smooth/Elliptical, Spiral, and Edge-on/Disturbed.
 
- Implemented backpropagation and mini-batch SGD from scratch in NumPy (no PyTorch)
- Built a custom 4-block CNN in PyTorch, then fine-tuned ResNet-18 using two-stage transfer learning
- Used Grad-CAM to visualise model attention, confirming the model detects disk geometry and dual nuclei in merging systems rather than just central brightness
- Misclassified edge-on galaxies reveal a real astrophysical degeneracy: projection effects make edge-on disks visually similar to smooth ellipticals at this resolution
- Reran both models across 3 fixed seeds to report results as mean ± standard deviation rather than a single run
- Deployed as a live Gradio app on Hugging Face Spaces and packaged with Docker for Google Cloud Run
 
| Model | Parameters | Test Accuracy |
|---|---:|---:|
| NumPy MLP | 1,082,115 | 75.8% |
| Custom CNN | 422,179 | 87.41% ± 0.39% |
| ResNet-18 fine-tuned | 11,178,051 | **89.78% ± 0.39%** |
 
**[View Project](https://github.com/Ashok1103/Machine-Learning-Portfolio/blob/main/Galaxy%20Classifier)** | **[Live Demo](https://ashok1103-galaxy-morphology-classifier.hf.space)**
 
---
 
### 3. LLM RAG Lensing Research
`LLM · RAG · Anthropic API · Embeddings · BM25 · Gradio`
 
Built a retrieval-augmented generation pipeline from scratch to answer questions about my weak gravitational lensing research paper, including an evaluation harness measuring retrieval accuracy and answer faithfulness, not just a working demo. No LangChain, no LlamaIndex: every component implemented directly so I can explain every design decision.
 
- Implemented a LaTeX-aware chunker that strips markup and splits the document into overlapping word chunks
- Embedded all chunks at startup using a local sentence-transformers model (all-MiniLM-L6-v2), stored as a numpy array
- Built hybrid retrieval combining cosine similarity with a BM25 keyword baseline, benchmarked against each other on a 35-question evaluation set with recall@1 and recall@3
- Wired retrieval to Claude (claude-sonnet-4-6) via the Anthropic API with a grounded system prompt that restricts answers to retrieved context
- Added an LLM-judge faithfulness pipeline scoring generated answers purely for groundedness, isolating hallucination from legitimate cross-chunk synthesis
- Deployed as a Gradio app with a retrieved chunks panel showing which excerpts the answer was drawn from
 
| Retrieval method | Recall@1 | Recall@3 |
|---|---|---|
| Cosine only | 0.543 | 0.686 |
| BM25 only | 0.486 | 0.714 |
| Hybrid | 0.571 | 0.800 |
 
**[View Project](https://github.com/Ashok1103/LLM-RAG-Lensing-Research)**
 
---
 
### 4. SciCite Citation Classifier
`NLP · Transformers · HuggingFace · DistilBERT · Fine-tuning · MLflow · Gradio`
 
Fine-tuned DistilBERT to classify why a sentence cites another paper (background, method, or result), using the SciCite dataset. Completed as a portfolio project to add NLP and transformer fine-tuning to a background otherwise focused on computer vision and tabular data.
 
- Fine-tuned `distilbert-base-uncased` on SciCite (8,194 train / 916 val / 1,859 test examples)
- Ran 3 training configurations varying learning rate and batch size, tracked with MLflow, then reran the best config across 3 seeds to report results as mean ± standard deviation rather than a single run
- Achieved 85.5% ± 0.1% test accuracy (mean ± std over 3 seeds) with per-class precision, recall, and F1
- Investigated whether a longer 256-token context window reduces truncation errors on long citation sentences, found no statistically meaningful improvement given the small affected subset, and documented this honestly rather than deploying an unproven change
- Deployed as a live Gradio app on Hugging Face Spaces, with a built-in warning when a sentence exceeds the model's token limit
 
**[View Project](https://github.com/Ashok1103/Machine-Learning-Portfolio/blob/main/SciCite%20Citation%20Classifier)** | **[Live Demo](https://huggingface.co/spaces/Ashok1103/scicite-citation-classifier)**
 
---
 
### 5. LoRA From Scratch
`Parameter-Efficient Fine-Tuning · PyTorch · LLMs · Hugging Face · MLflow`
 
Implemented the LoRA paper (Hu et al., 2021) from scratch in PyTorch and tested its main claims on SciCite citation intent classification with Qwen2.5-0.5B. Built as a follow-up to the SciCite project to go from using fine-tuning to understanding how parameter-efficient fine-tuning works under the hood.
 
- Wrote a `LoRALinear` layer from scratch (frozen base weight, low-rank matrices A and B, alpha/rank scaling, merge into base weights) without the PEFT library's LoRA layer, with 7 unit tests including merged vs unmerged outputs matching
- Cross-checked against the PEFT library (single seed): same 543,360 trainable parameters, 84.61% vs 84.06% validation accuracy
- Compared full fine-tuning, LoRA (r=8 on Wq and Wv) and QLoRA over 3 seeds: 84.61 ± 0.39, 84.54 ± 0.13 and 84.97 ± 0.45% validation accuracy. LoRA matched full fine-tuning with 909 times fewer trainable parameters and 3.67 GB vs 6.26 GB peak VRAM
- Ran single-seed ablations on rank (r=4, 8, 16, 64) and target modules: adding MLP adapters gave 85.59% validation accuracy (+0.98 points) at 3,861,120 parameters
- Benchmarked serving latency: merged LoRA matches full fine-tuning, unmerged is about 24% slower, QLoRA is about 2.1 times slower but uses 44% less memory
- Limitations: ablations are single seed, classification only, and tested on a 0.5B model only
 
**[View Project](https://github.com/Ashok1103/LoRA-from-scratch)**
 
---
 
## Skills
 
- **Languages:** Python
- **NLP & LLMs:** Hugging Face Transformers, DistilBERT, transformer fine-tuning, LoRA and QLoRA (PEFT), sentence-transformers, Anthropic API, retrieval-augmented generation (RAG), embeddings, cosine similarity, hybrid retrieval
- **Deep Learning:** PyTorch, torchvision, ResNet, transfer learning, Grad-CAM, CNNs, backpropagation
- **Machine Learning:** scikit-learn, Random Forest, Logistic Regression, K-Means, feature engineering, class imbalance handling, model evaluation (precision, recall, F1)
- **Data:** pandas, numpy, h5py, openpyxl, joblib
- **Visualization:** matplotlib, seaborn
- **MLOps & Deployment:** MLflow, Gradio, Hugging Face Spaces, Docker, Google Cloud Run, Git, Jupyter Lab, modular src/ architecture
 
---
 
## Contact
 
Feel free to reach out via GitHub for questions about any of these projects.
 
