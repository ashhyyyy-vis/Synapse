from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_models(X, y):
    rf = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    xgb = XGBClassifier(
        objective="multi:softprob",
        num_class=5,
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.1,
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )

    rf.fit(X, y)
    xgb.fit(X, y)

    return rf, xgb
