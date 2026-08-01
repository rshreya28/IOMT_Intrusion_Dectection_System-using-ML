"""
federated_trees.py
Decentralized ("federated") training for tree-based models.

Tree-based models (Random Forest, Decision Tree, XGBoost) can't average
weights like neural networks (no FedAvg equivalent) - instead, each
simulated hospital/client trains its OWN full local model on its OWN
local data only (never shared). Final predictions combine all clients'
models via soft voting (averaging predicted probabilities).
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier
import joblib
import os

MODEL_DIR = "models"


class FederatedEnsemble:
    def __init__(self, client_models, classes):
        self.client_models = client_models
        self.classes_ = classes

    def predict_proba(self, X):
        all_proba = np.array([m.predict_proba(X) for m in self.client_models])
        return all_proba.mean(axis=0)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]


def train_federated_baseline(client_data, save_as="federated_rf"):
    client_models = []
    for client in client_data:
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=20, class_weight="balanced",
            n_jobs=-1, random_state=42,
        )
        clf.fit(client["X_train"], client["y_train"])
        client_models.append(clf)
        print(f"  Client {client['client_id']}: local Random Forest trained "
              f"on {len(client['X_train'])} local samples")

    ensemble = FederatedEnsemble(client_models, classes=client_models[0].classes_)
    _evaluate_and_save(ensemble, client_data, save_as)
    return ensemble


def train_federated_cascade(client_data, save_as="federated_cascade",
                             uncertainty_threshold=0.85):
    client_cascades = []
    for client in client_data:
        X_train, y_train = client["X_train"], client["y_train"]

        dt = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42)
        dt.fit(X_train, y_train)

        y_train_binary = (y_train == "attack").astype(int)
        xgb = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=42,
        )
        xgb.fit(X_train, y_train_binary)

        client_cascades.append({"dt": dt, "xgb": xgb, "classes": dt.classes_})
        print(f"  Client {client['client_id']}: local cascade "
              f"(Decision Tree + XGBoost) trained on {len(X_train)} local samples")

    class CascadeEnsemble:
        def __init__(self, cascades, classes, uncertainty_threshold):
            self.cascades = cascades
            self.classes_ = classes
            self.uncertainty_threshold = uncertainty_threshold

        def predict_proba(self, X):
            all_proba = []
            for c in self.cascades:
                dt_proba = c["dt"].predict_proba(X)
                dt_confidence = dt_proba.max(axis=1)
                uncertain = dt_confidence < self.uncertainty_threshold

                final_proba = dt_proba.copy()
                if uncertain.sum() > 0:
                    xgb_proba_attack = c["xgb"].predict_proba(X[uncertain])[:, 1]
                    attack_idx = list(c["classes"]).index("attack")
                    benign_idx = list(c["classes"]).index("benign")
                    final_proba[uncertain, attack_idx] = xgb_proba_attack
                    final_proba[uncertain, benign_idx] = 1 - xgb_proba_attack

                all_proba.append(final_proba)

            return np.array(all_proba).mean(axis=0)

        def predict(self, X):
            proba = self.predict_proba(X)
            return self.classes_[proba.argmax(axis=1)]

    ensemble = CascadeEnsemble(client_cascades, client_cascades[0]["classes"], uncertainty_threshold)
    _evaluate_and_save(ensemble, client_data, save_as)
    return ensemble


def _evaluate_and_save(ensemble, client_data, save_as):
    X_test_all = np.concatenate([c["X_test"] for c in client_data])
    y_test_all = np.concatenate([c["y_test"] for c in client_data])

    y_pred = ensemble.predict(X_test_all)

    print(f"\n=== Federated ensemble ({save_as}) evaluation ===")
    print("Accuracy:", accuracy_score(y_test_all, y_pred))
    print(classification_report(y_test_all, y_pred))
    print(confusion_matrix(y_test_all, y_pred))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(ensemble, os.path.join(MODEL_DIR, f"{save_as}.pkl"))
    print(f"Saved federated ensemble to models/{save_as}.pkl")