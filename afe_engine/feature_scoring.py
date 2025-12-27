import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


class FeatureScorer:
    def __init__(self, task_type="classification"):
        """
        task_type: 'classification' or 'regression'
        """
        self.task_type = task_type

    def score_features(self, X, y):
        """
        Scores features using Mutual Information or Correlation
        """
        # Ensure numeric data only
        X_numeric = X.select_dtypes(include=[np.number]).fillna(0)

        if self.task_type == "classification":
            scores = mutual_info_classif(X_numeric, y, random_state=42)
        else:
            scores = mutual_info_regression(X_numeric, y, random_state=42)

        score_df = pd.DataFrame({
            "feature": X_numeric.columns,
            "score": scores
        }).sort_values(by="score", ascending=False)

        return score_df

    def correlation_scores(self, X, y):
        """
        Computes absolute Pearson correlation
        """
        X_numeric = X.select_dtypes(include=[np.number]).fillna(0)

        correlations = []
        for col in X_numeric.columns:
            corr = np.corrcoef(X_numeric[col], y)[0, 1]
            correlations.append(abs(corr))

        corr_df = pd.DataFrame({
            "feature": X_numeric.columns,
            "score": correlations
        }).sort_values(by="score", ascending=False)

        return corr_df
