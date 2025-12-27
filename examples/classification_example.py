from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from afe_engine.data_loader import DataLoader
from afe_engine.pipeline import AFETransformer


def main():
    # 1. Load data
    data_loader = DataLoader(
        file_path="datasets/uci_adult.csv",
        target_col="income"  # change if your dataset uses a different target name
    )

    X_train, X_test, y_train, y_test = data_loader.load_and_prepare()

    # 2. Build pipeline
    pipeline = Pipeline([
        ("feature_engineering", AFETransformer(
            k=25,
            task_type="classification",
            max_depth=2
        )),
        ("model", RandomForestClassifier(n_estimators=200,
    random_state=42))
    ])

    # 3. Train
    pipeline.fit(X_train, y_train)

    # 4. Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("Accuracy with Automated Feature Engineering:", round(acc * 100, 2), "%")


if __name__ == "__main__":
    main()
