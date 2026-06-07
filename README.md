# sEMG Gesture Classification using Ensemble Machine Learning

## Overview
This project implements an ensemble-based machine learning pipeline for classifying hand gestures using surface electromyography (sEMG) signals. The system combines signal processing, feature extraction, and classical machine learning models to achieve robust gesture recognition across subjects.

The pipeline uses window-based analysis of multi-channel sEMG data, extracts physiologically meaningful features, and employs an ensemble of Random Forest and XGBoost classifiers. Predictions are combined using confidence-based voting at the window level and majority voting at the trial level.

---

## Project Structure

Submission/
├── models/
│ ├── config.yaml
│ ├── rf_model.pkl
│ └── xgb_model.json
│
├── report/
│ └── Report.pdf
│
├── src/
│ ├── dataset.py
│ ├── preprocessing.py
│ ├── feature_extraction.py
│ ├── train.py
│ ├── evaluate.py
│ ├── inference.py
│ └── main.py
│
└── requirements.txt

---

## Dataset
- Modality: Surface electromyography (sEMG)
- Channels: 8 electrodes
- Processing: Window-based segmentation with overlap
- Evaluation: Subject-wise train/test split

**Note:** The dataset is not included in this submission. Update the dataset path in `src/main.py` before running.

---

## Signal Processing and Features

### Signal Processing
- Selection of numerical sEMG channels
- Window-based segmentation
- Subject-wise normalization

### Feature Engineering
- Time-domain features: RMS, SSC
- Spatial features: Inter-channel Pearson correlations

Feature pruning was explored during development but not retained, as tree-based models perform implicit feature selection and no consistent performance gains were observed.

---

## Machine Learning Models

- Random Forest classifier
- XGBoost classifier

### Ensemble Strategy
- Window-level: confidence-based model selection
- Trial-level: majority voting
- No additional trainable parameters introduced

---

## Installation

```bash
pip install -r requirements.txt
```

## Running the code

```bash
cd src
python main.py
```

## Output After Running the Pipeline

After executing `main.py`, the following outputs are produced:

- Trial-level accuracy and macro-averaged F1 score printed to the console
- Trial-level confusion matrix printed to the console
- Trained model files saved to the `models/` directory:
  - `rf_model.pkl`
  - `xgb_model.json`
  - `config.yaml`

These outputs confirm successful training, evaluation, and serialization of the ensemble model.

