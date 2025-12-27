from afe_engine.results_logger import log_results
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.pipeline import Pipeline

from afe_engine.data_loader import DataLoader
from afe_engine.pipeline import AFETransformer
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import numpy as np


MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42)
}

DATASETS = [
    {
        "name": "Adult Income",
        "path": "datasets/uci_adult.csv",
        "target": "income"
    },
    {
        "name": "Bank Marketing",
        "path": "datasets/bank.csv",
        "target": "y"
    }
]


def evaluate(y_true, y_pred, y_prob):
    metrics = {}

    # Accuracy always works
    metrics["accuracy"] = round(accuracy_score(y_true, y_pred), 4)

    # Detect unique labels
    labels = np.unique(y_true)

    # If only one class present, skip ROC-AUC & F1 safely
    if len(labels) < 2:
        metrics["roc_auc"] = "N/A"
        metrics["f1"] = "N/A"
        return metrics

    # Choose positive label automatically (second class)
    pos_label = labels[1]

    # ROC-AUC (convert to binary)
    try:
        y_true_binary = (y_true == pos_label).astype(int)
        metrics["roc_auc"] = round(roc_auc_score(y_true_binary, y_prob), 4)
    except Exception:
        metrics["roc_auc"] = "N/A"

    # F1-score
    try:
        metrics["f1"] = round(
            f1_score(y_true, y_pred, pos_label=pos_label),
            4
        )
    except Exception:
        metrics["f1"] = "N/A"

    return metrics


def run_experiment():
    for dataset in DATASETS:
        print(f"\n===== DATASET: {dataset['name']} =====")

        loader = DataLoader(
            file_path=dataset["path"],
            target_col=dataset["target"]
        )

        X_train, X_test, y_train, y_test = loader.load_and_prepare()

        for model_name, model in MODELS.items():
            print(f"\nModel: {model_name}")

            # -------- RAW FEATURES --------
            X_train_raw = X_train.select_dtypes(include="number")
            X_test_raw = X_test.select_dtypes(include="number")

            model.fit(X_train_raw, y_train)
            y_pred = model.predict(X_test_raw)
            y_prob = model.predict_proba(X_test_raw)[:, 1]

            raw_metrics = evaluate(y_test, y_pred, y_prob)

            # -------- ENGINEERED FEATURES --------
            pipeline = Pipeline([
                ("afe", AFETransformer(k=40, max_depth=3)),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)
            y_pred_eng = pipeline.predict(X_test)
            y_prob_eng = pipeline.predict_proba(X_test)[:, 1]

            eng_metrics = evaluate(y_test, y_pred_eng, y_prob_eng)

            # -------- RESULTS --------
            print("Raw Features      :", raw_metrics)
            print("Engineered Features:", eng_metrics)


if __name__ == "__main__":
    run_experiment()
