"""
train_decentralized.py
Trains the decentralized versions of Path A (Random Forest) and
Path 3 (Cascade), using federated ensembling across simulated hospitals.

Run: python src/train_decentralized.py --config config.yaml
"""

import argparse
import yaml

from data_loader import make_client_loaders_supervised
from federated_trees import train_federated_baseline, train_federated_cascade


def main(config_path):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print("== Loading and partitioning data across simulated clients (supervised) ==")
    client_data, feature_cols = make_client_loaders_supervised(config)

    print("\n== Training decentralized Path A: Federated Random Forest ==")
    train_federated_baseline(client_data, save_as="federated_rf")

    print("\n== Training decentralized Path 3: Federated Cascade (Decision Tree + XGBoost) ==")
    train_federated_cascade(client_data, save_as="federated_cascade")

    print("\nDone. Both decentralized models saved to models/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)