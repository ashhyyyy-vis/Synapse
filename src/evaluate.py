import numpy as np
from scipy.stats import mode
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

def ensemble_predict(rf, xgb, X):
    rf_p = rf.predict_proba(X)
    xgb_p = xgb.predict_proba(X)
    rf_c = rf_p.max(axis=1)
    xgb_c = xgb_p.max(axis=1)

    preds = []
    for i in range(len(X)):
        preds.append(
            np.argmax(rf_p[i]) if rf_c[i] >= xgb_c[i]
            else np.argmax(xgb_p[i])
        )
    return np.array(preds)

def trial_level_metrics(y_true, y_pred, trials):
    yt, yp = [], []
    for t in np.unique(trials):
        idx = trials == t
        yt.append(mode(y_true[idx], keepdims=False).mode)
        yp.append(mode(y_pred[idx], keepdims=False).mode)

    return (
        accuracy_score(yt, yp),
        confusion_matrix(yt, yp)
    )

def trial_level_metrics(y_true, y_pred, trials):
    yt, yp = [], []
    for t in np.unique(trials):
        idx = trials == t
        yt.append(mode(y_true[idx], keepdims=False).mode)
        yp.append(mode(y_pred[idx], keepdims=False).mode)

    return {
        "accuracy": accuracy_score(yt, yp),
        "f1_macro": f1_score(yt, yp, average="macro"),
        "confusion_matrix": confusion_matrix(yt, yp)
    }

def rf_complexity(rf):
    total_nodes = sum(est.tree_.node_count for est in rf.estimators_)
    avg_depth = np.mean([est.tree_.max_depth for est in rf.estimators_])
    return total_nodes, avg_depth

def xgb_complexity(xgb):
    booster = xgb.get_booster()
    trees = booster.get_dump()
    total_nodes = sum(tree.count("leaf") for tree in trees)
    return len(trees), total_nodes
