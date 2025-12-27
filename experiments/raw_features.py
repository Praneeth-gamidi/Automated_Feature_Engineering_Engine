from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from afe_engine.data_loader import DataLoader
from afe_engine.results_logger import log_results


def main():
    # Load data
    data_loader = DataLoader(
        file_path="datasets/uci_adult.csv",
        target_col="income"
    )

    # ---- LOAD DATA FIRST ----
    X_train, X_test, y_train, y_test = data_loader.load_and_prepare()

    # ---- DISPLAY RAW FEATURES ----
    print("===== RAW FEATURES =====")
    raw_features = X_train.select_dtypes(include="number")
    print("Raw feature count:", raw_features.shape[1])
    print("Raw feature names:")
    print(list(raw_features.columns))

    # ---- TRAIN MODEL ----
    model = RandomForestClassifier(n_estimators=200,
    random_state=42)
    model.fit(raw_features, y_train)

    # ---- EVALUATE ----
    X_test_raw = X_test.select_dtypes(include="number")
    y_pred = model.predict(X_test_raw)
    acc = accuracy_score(y_test, y_pred)

    print("Accuracy with Raw Features:", round(acc * 100, 2), "%")

    # Compute additional metrics when possible
    try:
        y_proba = model.predict_proba(X_test_raw)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc_auc = None
    try:
        f1 = f1_score(y_test, y_pred)
    except Exception:
        f1 = None

    # Log results
    log_results({
        "dataset": "Adult Income",
        "model": type(model).__name__,
        "feature_type": "raw",
        "use_polynomial": False,
        "use_binning": False,
        "use_target_encoding": False,
        "accuracy": round(float(acc), 4),
        "f1": None if f1 is None else round(float(f1), 4),
        "roc_auc": None if roc_auc is None else round(float(roc_auc), 4),
    })


if __name__ == "__main__":
    main()
