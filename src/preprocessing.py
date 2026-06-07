import numpy as np
import pandas as pd
from feature_extraction import extract_features

def extract_window_features(csv_path, window_size=256, step_size=128):
    df = pd.read_csv(csv_path)
    df = df.select_dtypes(include=[np.number])

    if df.shape[1] > 8:
        df = df.iloc[:, -8:]

    data = df.to_numpy(dtype=np.float64)
    features = []

    for start in range(0, data.shape[0] - window_size + 1, step_size):
        window = data[start:start + window_size]
        features.append(extract_features(window))

    return np.array(features)

def subject_wise_normalization(X, subjects):
    Xn = np.zeros_like(X)
    for s in np.unique(subjects):
        idx = subjects == s
        mu = X[idx].mean(axis=0)
        std = X[idx].std(axis=0)
        std[std == 0] = 1.0
        Xn[idx] = (X[idx] - mu) / std
    return Xn
