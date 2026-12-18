# WatSPEED Enrollment Prediction - ML Portfolio Project

Author: Ashok Kumar Ramu
Role: Market Research Analyst Co-op - WatSPEED, University of Waterloo

---

## Overview

WatSPEED is the University of Waterloo's professional development division. This project was completed as a final deliverable during my co-op term.

The original goal was to build a machine learning pipeline that predicts whether a learner will remain enrolled or drop out, based on features like course type, geography, and professional background. A secondary analysis used K-Means clustering to identify distinct learner segments.

This version of the project is a methodology rewrite. Partway through fixing data leakage in the original pipeline, I deleted both the raw and processed learner data from my machine for privacy reasons, before the corrected pipeline could be re-run. The sections below are honest about what that means for the numbers below.

---

## Project Structure

```
watspeed-enrollment-ml/
├── data/
│   ├── raw/                        ← original enrollment files (deleted, not recoverable)
│   └── processed/                  ← cleaned data (deleted, not recoverable)
├── notebooks/
│   ├── 01_data_processing.ipynb    ← LinkedIn ad data processing
│   ├── 02_data_analysis.ipynb      ← EDA and feature engineering (not included)
│   └── 03_ml_model.ipynb           ← model training and evaluation
├── src/
│   ├── preprocess.py               ← data cleaning functions
│   ├── train.py                    ← model training logic
│   └── evaluate.py                 ← evaluation metrics and plots
├── outputs/
│   ├── figures/                    ← saved charts
│   └── models/                     ← saved trained models (not included)
├── requirements.txt
└── README.md
```

> **Note:** Raw and processed data, 02_data_analysis, and trained models are excluded from this repository and no longer exist on my machine. The data contained enrollment records belonging to real learners and was the property of WatSPEED, University of Waterloo. It was deleted once I no longer needed it, which also means it can't be used to re-validate the fixes described below.

---

## Models

| Model | AUC-ROC | Notes |
|---|---|---|
| Logistic Regression | 0.59 | Single train/test split, known leakage, see below |
| Random Forest | 0.54 | Single train/test split, known leakage, see below |

Both models use `class_weight='balanced'` to handle the roughly 89.3% enrolled / 10.7% dropped class imbalance (2,367 vs 284 records). That reweighting also distorts predicted probabilities, so these numbers reflect ranking ability, not calibrated probability estimates.

---

## Why these numbers are not reliable

I went back to properly validate this project and found real problems with how it was originally measured:

- **Single split only.** There was never any cross-validation, so 0.59 and 0.54 are each the result of one specific 80/20 split with a fixed random seed. A different split could move them noticeably in either direction.
- **Job family capping leaked test data into training.** The top-30 job family categories were chosen using `value_counts()` over the entire dataset, test rows included, before the split happened. The held-out set helped decide which categories the model was even allowed to see as distinct.
- **One-hot encoding had the same problem.** The dummy columns for Course Title, Province, Program, and Job Family were built from the full combined dataset, not fit on the training fold alone.
- **No baseline comparison existed.** With an 89.3/10.7 class split, a dummy classifier predicting the majority class gets fairly high accuracy for free. Without that baseline sitting next to 0.59 and 0.54, there was no way to tell if the models were adding real signal.

I wrote a corrected version of the pipeline that wraps the job family capping and one-hot encoding inside a single scikit-learn `Pipeline`, so each cross-validation fold would fit its own encoding and its own top-30 list using only its training data. That code is ready in `src/train.py`. It has not been run, because the data it needs to run against no longer exists on my machine.

**What I did not get to do:** confirm new AUC numbers with a confidence interval across 5 folds, add the dummy baseline for comparison, check calibration with a reliability curve and Brier score, or run a permutation test to see whether the models beat chance. None of that can happen without a fresh data export.

---

## Why the signal might be weak (untested hypotheses)

These are explanations that would fit the evidence (both models barely beating or falling short of a 0.5 AUC), but I have no way to test any of them without the data back:

- The available features (course, geography, job family) describe who a learner is, not necessarily why they'd drop a course partway through, which may be driven by factors not captured here (workload, timing, personal circumstances).
- Only 284 dropped records existed in total, which limits how much a model can learn about that class regardless of how the pipeline is built.
- The "Enrolled" label may bundle together learners who completed the course and learners who are still mid-course and simply haven't dropped yet, which would blur the distinction the model is trying to learn.

All three are plausible, not confirmed. I'm flagging them as open questions rather than conclusions.

---

## What I would need next

1. A fresh data export from WatSPEED, if that access is still available to me.
2. Re-run the corrected pipeline in `src/train.py` against that export.
3. 5-fold stratified cross-validation with a confidence interval on AUC for both models.
4. A `DummyClassifier` baseline reported alongside both models.
5. A calibration check (reliability curve plus Brier score) for each model.
6. A permutation test to check whether either model's AUC is distinguishable from chance.
7. Recompute the enrolled/dropped ratio from the fresh export to confirm it still matches 89.3%/10.7%.

Until one of those happens, the 0.59 and 0.54 above should be read as historical numbers from a flawed measurement, not as a current claim about model performance.

---

## Feature Engineering

- Merged enrollment data across different programs
- Extracted job family from raw job titles using rule-based parsing (handling 491 unique values)
- Capped job family at top 30 categories, grouping the remainder as `Other`, now fit per cross-validation fold in the corrected pipeline rather than on the full dataset
- One-hot encoded course title, province, program, and job family, also now fit per fold

---

## Tech Stack

- Python 3.13
- pandas, numpy
- scikit-learn
- matplotlib
- openpyxl
- joblib

---

## Figures

These are from the original single-split run and are kept for historical reference. They have not been regenerated under the corrected pipeline.

**Random Forest - Feature Importance**
![Feature Importance](outputs/figures/rf_feature_importance.png)

**Confusion Matrices**
![LR Confusion Matrix](outputs/figures/lr_confusion_matrix.png)
![RF Confusion Matrix](outputs/figures/rf_confusion_matrix.png)

**K-Means Elbow Plot**
![Elbow Plot](outputs/figures/kmeans_elbow.png)
