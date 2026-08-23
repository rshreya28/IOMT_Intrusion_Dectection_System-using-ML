"""
alert_engine.py

Takes simulated device traffic and runs each row
through the trained baseline Random Forest model.
"""

import pandas as pd
import joblib
import os
from datetime import datetime

from simulate_traffic import stream_traffic


# ---------------------------------------------------------
# FIND PROJECT ROOT
# ---------------------------------------------------------

# alert_engine.py is inside:
# project_root/src/alert_engine.py

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "baseline_rf.pkl"
)

FEATURE_COLS_PATH = os.path.join(
    MODEL_DIR,
    "feature_columns.txt"
)


def load_model_and_features():

    print("Loading model from:", MODEL_PATH)
    print("Feature file:", FEATURE_COLS_PATH)

    model = joblib.load(MODEL_PATH)

    with open(FEATURE_COLS_PATH, "r") as f:
        feature_cols = f.read().splitlines()

    return model, feature_cols


def row_to_features(row, feature_cols):

    values = {
        col: row[col]
        for col in feature_cols
    }

    return pd.DataFrame([values])


def generate_alerts(sample_size=100, delay=0.0):

    model, feature_cols = load_model_and_features()

    for device, row in stream_traffic(
        sample_size=sample_size,
        delay=delay
    ):

        X = row_to_features(row, feature_cols)

        prediction = model.predict(X)[0]

        proba = model.predict_proba(X)[0]

        confidence = max(proba)

        true_label = row.get(
            "label",
            "unknown"
        )

        alert = {

            "timestamp":
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

            "device":
                device,

            "status":
                "suspicious"
                if prediction == "attack"
                else "normal",

            "confidence":
                round(float(confidence), 4),

            "true_label":
                true_label,
        }

        yield alert


# ---------------------------------------------------------
# TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "Running alert engine "
        "on simulated traffic...\n"
    )

    for i, alert in enumerate(
        generate_alerts(sample_size=15)
    ):

        flag = (
            "🔴"
            if alert["status"] == "suspicious"
            else "🟢"
        )

        print(
            f"{flag} "
            f"[{alert['timestamp']}] "
            f"{alert['device']:35s} "
            f"| Status: "
            f"{alert['status']:10s} "
            f"| Confidence: "
            f"{alert['confidence']:.2%} "
            f"| (true: "
            f"{alert['true_label']})"
        )