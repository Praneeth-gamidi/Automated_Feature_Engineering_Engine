from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from afe_engine.data_loader import DataLoader
from afe_engine.pipeline import AFETransformer
from afe_engine.results_logger import log_results


def main():
    # Load data
    data_loader = DataLoader(
        file_path="datasets/uci_adult.csv",
        target_col="income"
    )

    X_train, X_test, y_train, y_test = data_loader.load_and_prepare()

    # Build pipeline with Automated Feature Engineering
    pipeline = Pipeline([
        ("afe", AFETransformer(
            k=80,
            task_type="classification",
            max_depth=4,
            use_binning=True,
            n_bins=5
        )),
        ("model", GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ])

    # -------- TRAIN PIPELINE --------
    pipeline.fit(X_train, y_train)

    # -------- DISPLAY ENGINEERED FEATURES (SAFE) --------
    afe_step = pipeline.named_steps["afe"]

    # Generate engineered features ONLY for inspection
    X_engineered = afe_step.transform(X_train)

    print("\n===== AUTOMATED (ENGINEERED) FEATURES =====")
    print("Total engineered features:", X_engineered.shape[1])
    print("Feature names:")

    for i, col in enumerate(X_engineered.columns, start=1):
        print(f"{i}. {col}")

    # -------- EVALUATE --------
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Compute additional metrics when possible
    try:
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc_auc = None
    try:
        f1 = f1_score(y_test, y_pred)
    except Exception:
        f1 = None

    print("\nAccuracy with Engineered Features:", round(acc * 100, 2), "%")

    # Log results
    afe = pipeline.named_steps["afe"]
    model_name = type(pipeline.named_steps["model"]).__name__
    log_results({
        "dataset": "Adult Income",
        "model": model_name,
        "feature_type": "engineered",
        "use_polynomial": getattr(afe, "use_polynomial", False),
        "use_binning": getattr(afe, "use_binning", False),
        "use_target_encoding": getattr(afe, "use_target_encoding", False),
        "accuracy": round(float(acc), 4),
        "f1": None if f1 is None else round(float(f1), 4),
        "roc_auc": None if roc_auc is None else round(float(roc_auc), 4),
    })


if __name__ == "__main__":
    main()
