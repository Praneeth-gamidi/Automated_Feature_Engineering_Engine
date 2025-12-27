import pandas as pd
from sklearn.model_selection import train_test_split


class DataLoader:
    def __init__(self, file_path, target_col, test_size=0.2, random_state=42):
        self.file_path = file_path
        self.target_col = target_col
        self.test_size = test_size
        self.random_state = random_state

    def load_data(self):
        """
        Loads dataset from CSV
        """
        df = pd.read_csv(self.file_path, sep=None, engine="python")

        return df

    def preprocess(self, df):
        """
        Basic preprocessing:
        - Drop rows with missing target
        - Separate X and y
        """
        df = df.dropna(subset=[self.target_col])

        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]

        return X, y

    def split(self, X, y):
        """
        Train-test split
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y if y.nunique() <= 10 else None
        )
        return X_train, X_test, y_train, y_test

    def load_and_prepare(self):
        """
        Complete pipeline:
        CSV → preprocess → split
        """
        df = self.load_data()
        X, y = self.preprocess(df)
        return self.split(X, y)
