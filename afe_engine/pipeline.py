from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures, KBinsDiscretizer
import pandas as pd

from afe_engine.feature_generation import FeatureGenerator
from afe_engine.feature_scoring import FeatureScorer
from afe_engine.feature_selection import FeatureSelector


class AFETransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        k=40,
        task_type="classification",
        max_depth=3,
        use_polynomial=True,
        poly_degree=2,
        use_binning=False,
        n_bins=5,
        use_target_encoding=False
    ):
        self.k = k
        self.task_type = task_type
        self.max_depth = max_depth

        # Feature flags
        self.use_polynomial = use_polynomial
        self.poly_degree = poly_degree
        self.use_binning = use_binning
        self.n_bins = n_bins
        self.use_target_encoding = use_target_encoding

        # Internal objects
        self.poly = None
        self.binner = None
        self.target_encoding_maps = {}
        self.global_target_mean = None

        self.generator = FeatureGenerator(max_depth=self.max_depth)
        self.scorer = FeatureScorer(task_type=self.task_type)
        self.selector = FeatureSelector(k=self.k)

    # ================= FIT =================
    def fit(self, X, y):
        X = X.copy()

        # ===== Polynomial Features (FIT) =====
        if self.use_polynomial:
            numeric_cols = X.select_dtypes(include="number").columns

            self.poly = PolynomialFeatures(
                degree=self.poly_degree,
                include_bias=False
            )

            poly_array = self.poly.fit_transform(X[numeric_cols])
            poly_feature_names = self.poly.get_feature_names_out(numeric_cols)

            # remove original numeric features
            original_feature_names = set(numeric_cols)
            poly_only_mask = [
                name not in original_feature_names
                for name in poly_feature_names
            ]

            poly_array = poly_array[:, poly_only_mask]
            poly_feature_names = poly_feature_names[poly_only_mask]

            X_poly = pd.DataFrame(
                poly_array,
                columns=poly_feature_names,
                index=X.index
            )

            X = pd.concat([X, X_poly], axis=1)

        # ===== Binning (FIT) =====
        if self.use_binning:
            numeric_cols = X.select_dtypes(include="number").columns

            self.binner = KBinsDiscretizer(
                n_bins=self.n_bins,
                encode="ordinal",
                strategy="quantile"
            )

            binned_array = self.binner.fit_transform(X[numeric_cols])
            binned_cols = [f"{col}_bin" for col in numeric_cols]

            X_binned = pd.DataFrame(
                binned_array,
                columns=binned_cols,
                index=X.index
            )

            X = pd.concat([X, X_binned], axis=1)

        # ===== Target Encoding (FIT) =====
        if self.use_target_encoding:
            cat_cols = X.select_dtypes(include="object").columns

            self.global_target_mean = y.mean()
            self.target_encoding_maps = {}

            for col in cat_cols:
                mapping = y.groupby(X[col]).mean()
                self.target_encoding_maps[col] = mapping
                X[col] = X[col].map(mapping).fillna(self.global_target_mean)

        # ===== Feature Generation =====
        X_features = self.generator.generate_features(X)

        # ===== Feature Scoring =====
        score_df = self.scorer.score_features(X_features, y)

        # ===== Feature Selection =====
        self.selector.fit(score_df)

        return self

    # ================= TRANSFORM =================
    def transform(self, X):
        X = X.copy()

        # ===== Polynomial Features (TRANSFORM) =====
        if self.use_polynomial and self.poly is not None:
            numeric_cols = X.select_dtypes(include="number").columns

            poly_array = self.poly.transform(X[numeric_cols])
            poly_feature_names = self.poly.get_feature_names_out(numeric_cols)

            original_feature_names = set(numeric_cols)
            poly_only_mask = [
                name not in original_feature_names
                for name in poly_feature_names
            ]

            poly_array = poly_array[:, poly_only_mask]
            poly_feature_names = poly_feature_names[poly_only_mask]

            X_poly = pd.DataFrame(
                poly_array,
                columns=poly_feature_names,
                index=X.index
            )

            X = pd.concat([X, X_poly], axis=1)

        # ===== Binning (TRANSFORM) =====
        if self.use_binning and self.binner is not None:
            numeric_cols = X.select_dtypes(include="number").columns

            binned_array = self.binner.transform(X[numeric_cols])
            binned_cols = [f"{col}_bin" for col in numeric_cols]

            X_binned = pd.DataFrame(
                binned_array,
                columns=binned_cols,
                index=X.index
            )

            X = pd.concat([X, X_binned], axis=1)

        # ===== Target Encoding (TRANSFORM) =====
        if self.use_target_encoding:
            for col, mapping in self.target_encoding_maps.items():
                if col in X.columns:
                    X[col] = X[col].map(mapping).fillna(self.global_target_mean)

        # ===== Feature Generation =====
        X_features = self.generator.generate_features(X)

        # ===== Feature Selection =====
        X_selected = self.selector.transform(X_features)

        return X_selected
