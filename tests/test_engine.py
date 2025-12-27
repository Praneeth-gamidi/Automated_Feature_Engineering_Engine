import pandas as pd

from afe_engine.data_loader import DataLoader
from afe_engine.feature_generation import FeatureGenerator
from afe_engine.feature_scoring import FeatureScorer
from afe_engine.feature_selection import FeatureSelector
from afe_engine.pipeline import AFETransformer


def test_data_loader():
    loader = DataLoader(
        file_path="datasets/uci_adult.csv",
        target_col="income"
    )
    X_train, X_test, y_train, y_test = loader.load_and_prepare()

    assert X_train.shape[0] > 0
    assert y_train.shape[0] > 0
    print("✅ DataLoader test passed")


def test_feature_generation():
    df = pd.read_csv("datasets/uci_adult.csv").head(100)
    X = df.drop(columns=["income"])

    generator = FeatureGenerator(max_depth=1)
    features = generator.generate_features(X)

    assert features.shape[1] > X.shape[1]
    print("✅ Feature generation test passed")


def test_feature_scoring_and_selection():
    df = pd.read_csv("datasets/uci_adult.csv").head(100)
    X = df.drop(columns=["income"])
    y = df["income"]

    generator = FeatureGenerator(max_depth=1)
    X_features = generator.generate_features(X)

    scorer = FeatureScorer(task_type="classification")
    score_df = scorer.score_features(X_features, y)

    selector = FeatureSelector(k=10)
    X_selected = selector.fit_transform(X_features, score_df)

    assert X_selected.shape[1] == 10
    print("✅ Feature scoring & selection test passed")


def test_full_pipeline():
    df = pd.read_csv("datasets/uci_adult.csv").head(200)
    X = df.drop(columns=["income"])
    y = df["income"]

    afe = AFETransformer(k=10, task_type="classification")
    afe.fit(X, y)
    X_transformed = afe.transform(X)

    assert X_transformed.shape[1] == 10
    print("✅ Full pipeline test passed")


if __name__ == "__main__":
    test_data_loader()
    test_feature_generation()
    test_feature_scoring_and_selection()
    test_full_pipeline()

    print("\n🎉 All tests passed successfully!")
