class FeatureSelector:
    def __init__(self, k=20):
        """
        k: number of top features to select
        """
        self.k = k
        self.selected_features = None

    def fit(self, score_df):
        """
        Stores top-k feature names based on score
        """
        self.selected_features = score_df["feature"].head(self.k).tolist()
        return self

    def transform(self, X):
        """
        Reduces feature set to selected features
        """
        if self.selected_features is None:
            raise ValueError("FeatureSelector is not fitted yet.")

        return X[self.selected_features]

    def fit_transform(self, X, score_df):
        """
        Fit + transform in one step
        """
        self.fit(score_df)
        return self.transform(X)
