"""
simulate_traffic.py

Simulates a live stream of medical IoT device traffic by replaying rows
from test_iomt.csv one at a time, each tagged with a fake device name.

This feeds the alert engine which uses the trained model to flag
suspicious activity per device.
"""

import pandas as pd
import random
import time
import os


# ---------------------------------------------------------
# FIND PROJECT ROOT
# ---------------------------------------------------------

# This file is inside:
# project_root/src/simulate_traffic.py

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "test_iomt_demo.csv"
)


# ---------------------------------------------------------
# FAKE MEDICAL DEVICE FLEET
# ---------------------------------------------------------

DEVICE_NAMES = [
    "ECG Monitor - Room 101",
    "Infusion Pump - Room 102",
    "SpO2 Sensor - Room 103",
    "Patient Vitals Hub - ICU-1",
    "Insulin Pump - Room 104",
    "EEG Monitor - Room 105",
    "Smart Bed Sensor - Room 106",
    "Blood Pressure Monitor - Room 107",
]


# ---------------------------------------------------------
# STREAM TRAFFIC
# ---------------------------------------------------------

def stream_traffic(sample_size=2000, delay=0.0, seed=42):
    """
    Yields (device_name, row_as_series) one at a time,
    simulating live incoming traffic from IoMT devices.

    sample_size:
        Number of rows to sample from the test dataset.

    delay:
        Delay between events in seconds.

    seed:
        Random seed for repeatable simulation.
    """

    random.seed(seed)

    # Check that the dataset exists
    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(
            f"Dataset file not found: {TEST_PATH}\n"
            f"Make sure test_iomt.csv exists inside data/raw/"
        )

    # Load test dataset
    df = pd.read_csv(TEST_PATH)

    # Random sample
    df_sample = df.sample(
        n=min(sample_size, len(df)),
        random_state=seed
    ).reset_index(drop=True)

    # Stream rows one by one
    for _, row in df_sample.iterrows():

        device = random.choice(DEVICE_NAMES)

        yield device, row

        if delay > 0:
            time.sleep(delay)


# ---------------------------------------------------------
# MANUAL TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    print("Dataset path:", TEST_PATH)

    print("\nSimulating live traffic (first 10 events)...\n")

    for i, (device, row) in enumerate(
        stream_traffic(sample_size=10)
    ):

        true_label = row.get(
            "label",
            "unknown"
        )

        print(
            f"[{i + 1}] "
            f"Device: {device:35s} "
            f"| True label: {true_label}"
        )