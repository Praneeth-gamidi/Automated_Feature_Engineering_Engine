import pandas as pd
import featuretools as ft


class FeatureGenerator:
    def __init__(self, max_depth=2):
        """
        max_depth controls feature complexity
        """
        self.max_depth = max_depth

    def generate_features(self, X):
        """
        Generates features using Featuretools
        """
        # Ensure index exists
        X = X.copy()
        X["index_id"] = X.index

        # Create EntitySet
        es = ft.EntitySet(id="data")

        es = es.add_dataframe(
            dataframe_name="input_data",
            dataframe=X,
            index="index_id"
        )

        # Deep Feature Synthesis
        feature_matrix, feature_defs = ft.dfs(
            entityset=es,
            target_dataframe_name="input_data",
            max_depth=self.max_depth,
            verbose=False
        )

        # Drop index column after feature generation
        if "index_id" in feature_matrix.columns:
            feature_matrix = feature_matrix.drop(columns=["index_id"])

        return feature_matrix
