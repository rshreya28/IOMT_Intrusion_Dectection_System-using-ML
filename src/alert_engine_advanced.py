"""
alert_engine_advanced.py

Uses the federated autoencoder model (Path B)
instead of the baseline Random Forest.

Flags traffic as suspicious when reconstruction
error exceeds the saved threshold.
"""

import pandas as pd
import numpy as np
import torch
import joblib
import os
from datetime import datetime

from simulate_traffic import stream_traffic
from model import LightIDSAutoencoder
from explain import AlertExplainer


# ---------------------------------------------------------
# FIND PROJECT ROOT
# ---------------------------------------------------------

# alert_engine_advanced.py is inside:
# project_root/src/alert_engine_advanced.py

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models"
)


# ---------------------------------------------------------
# MODEL FILE PATHS
# ---------------------------------------------------------

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "federated_autoencoder.pt"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "federated_scaler.pkl"
)

FEATURE_NAMES_PATH = os.path.join(
    MODEL_DIR,
    "federated_feature_names.txt"
)

THRESHOLD_PATH = os.path.join(
    MODEL_DIR,
    "federated_threshold.txt"
)


def load_advanced_artifacts():

    print("Loading advanced model:")
    print(MODEL_PATH)

    print("Loading scaler:")
    print(SCALER_PATH)

    print("Loading feature names:")
    print(FEATURE_NAMES_PATH)

    print("Loading threshold:")
    print(THRESHOLD_PATH)

    # ---------------------------------------------
    # Feature names
    # ---------------------------------------------

    with open(
        FEATURE_NAMES_PATH,
        "r"
    ) as f:

        feature_names = (
            f.read()
            .splitlines()
        )

    # ---------------------------------------------
    # Threshold
    # ---------------------------------------------

    with open(
        THRESHOLD_PATH,
        "r"
    ) as f:

        threshold = float(
            f.read().strip()
        )

    # ---------------------------------------------
    # Scaler
    # ---------------------------------------------

    scaler = joblib.load(
        SCALER_PATH
    )

    # ---------------------------------------------
    # Autoencoder
    # ---------------------------------------------

    model = LightIDSAutoencoder(
        input_dim=len(feature_names)
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=torch.device("cpu")
        )
    )

    model.eval()

    return (
        model,
        scaler,
        feature_names,
        threshold
    )


def row_to_scaled_tensor(
    row,
    feature_names,
    scaler
):

    values = np.array(
        [
            [
                row[col]
                for col in feature_names
            ]
        ],
        dtype=np.float32
    )

    scaled = scaler.transform(
        values
    )

    return (
        torch.tensor(
            scaled,
            dtype=torch.float32
        ),
        scaled[0]
    )


def generate_alerts_advanced(
    sample_size=100,
    delay=0.0,
    explain_every=1
):

    """
    Federated Autoencoder alert generator.

    explain_every:
    Runs SHAP explanation every Nth
    suspicious event.
    """

    (
        model,
        scaler,
        feature_names,
        threshold
    ) = load_advanced_artifacts()


    # -------------------------------------------------
    # SHAP background data
    # -------------------------------------------------

    background = (
        np.random
        .RandomState(42)
        .randn(
            50,
            len(feature_names)
        )
        .astype(np.float32)
    )


    explainer = AlertExplainer(
        model,
        background,
        feature_names,
        top_k=3
    )


    suspicious_count = 0


    # -------------------------------------------------
    # Process traffic
    # -------------------------------------------------

    for device, row in stream_traffic(
        sample_size=sample_size,
        delay=delay
    ):

        x_tensor, x_scaled = (
            row_to_scaled_tensor(
                row,
                feature_names,
                scaler
            )
        )


        # ---------------------------------------------
        # Reconstruction error
        # ---------------------------------------------

        error = (
            model
            .reconstruction_error(
                x_tensor
            )
            .item()
        )


        is_suspicious = (
            error > threshold
        )


        reason = None


        # ---------------------------------------------
        # SHAP explanation
        # ---------------------------------------------

        if is_suspicious:

            suspicious_count += 1

            if (
                suspicious_count
                % explain_every
                == 0
            ):

                reason = (
                    explainer
                    .format_alert(
                        x_scaled
                    )
                )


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
                (
                    "suspicious"
                    if is_suspicious
                    else "normal"
                ),

            "reconstruction_error":
                round(
                    float(error),
                    4
                ),

            "reason":
                reason or "",

            "true_label":
                true_label
        }


        yield alert


# ---------------------------------------------------------
# TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "Running ADVANCED "
        "(federated autoencoder)...\n"
    )

    for i, alert in enumerate(
        generate_alerts_advanced(
            sample_size=15
        )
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
            f"| Error: "
            f"{alert['reconstruction_error']:.4f} "
            f"| (true: "
            f"{alert['true_label']})"
        )

        if alert["reason"]:

            print(
                f"    {alert['reason']}"
            )