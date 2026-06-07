import joblib
import yaml
from xgboost import XGBClassifier

def load_models():
    rf = joblib.load("../models/rf_model.pkl")

    xgb = XGBClassifier()
    xgb.load_model("../models/xgb_model.json")

    with open("../models/config.yaml") as f:
        config = yaml.safe_load(f)

    return rf, xgb, config
