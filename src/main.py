import numpy as np
import joblib
import os

from dataset import load_dataset
from preprocessing import subject_wise_normalization
from train import train_models
from evaluate import ensemble_predict, trial_level_metrics

ROOT_DIR = "PATH_TO_DATASET"

# ---- load data ----
X, y, trials, subjects = load_dataset(ROOT_DIR)

# ---- normalize ----
X = subject_wise_normalization(X, subjects)

# ---- subject-wise split ----
train_subjects = np.arange(1, 21)
test_subjects  = np.arange(21, 26)

train_idx = np.isin(subjects, train_subjects)
test_idx  = np.isin(subjects, test_subjects)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
trial_test = trials[test_idx]

# ---- train ----
rf, xgb = train_models(X_train, y_train)

# ---- ensemble inference ----
y_pred_windows = ensemble_predict(rf, xgb, X_test)

# ---- evaluation ----
metrics = trial_level_metrics(y_test, y_pred_windows, trial_test)

print("Trial Accuracy:", metrics["accuracy"])
print("Macro F1:", metrics["f1_macro"])
print("Confusion Matrix:\n", metrics["confusion_matrix"])

