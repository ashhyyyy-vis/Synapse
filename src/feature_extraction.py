import numpy as np
from itertools import combinations

def rms(x):
    return np.sqrt(np.mean(x**2))

def slope_sign_change(x, threshold=0.01):
    x1, x2, x3 = x[:-2], x[1:-1], x[2:]
    return np.sum(
        ((x2 - x1) * (x2 - x3) > 0) &
        ((np.abs(x2 - x1) >= threshold) |
         (np.abs(x2 - x3) >= threshold))
    )

def inter_channel_correlation(window):
    feats = []
    for i, j in combinations(range(window.shape[1]), 2):
        corr = np.corrcoef(window[:, i], window[:, j])[0, 1]
        feats.append(0.0 if np.isnan(corr) else corr)
    return feats

def extract_features(window):
    feats = []
    for ch in range(window.shape[1]):
        sig = window[:, ch]
        feats.extend([
            rms(sig),
            slope_sign_change(sig)
        ])
    feats.extend(inter_channel_correlation(window))
    return feats
