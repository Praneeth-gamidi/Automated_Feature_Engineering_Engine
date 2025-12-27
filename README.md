# Automated Feature Engineering Engine

## 📌 Overview
This project implements an **Automated Feature Engineering Engine** for tabular datasets.
It automatically generates, scores, and selects the best features and integrates seamlessly
with **scikit-learn pipelines**.

The goal is to improve model performance compared to using raw features.

---

## 🧠 Key Features
- Automated feature generation using Featuretools
- Feature scoring using Mutual Information / Correlation
- Top-k feature selection
- Fully compatible with scikit-learn pipelines
- Benchmark comparison: raw vs engineered features

---

## 🛠 Tech Stack
- Python
- pandas
- scikit-learn
- Featuretools

---

## 📁 Project Structure
automated-feature-engineering-engine/
│
├── afe_engine/
│ ├── data_loader.py
│ ├── feature_generation.py
│ ├── feature_scoring.py
│ ├── feature_selection.py
│ └── pipeline.py
│
├── datasets/
│ └── uci_adult.csv
│
├── experiments/
│ ├── raw_features.py
│ ├── engineered_features.py
│ └── benchmark.py
│
├── examples/
│ └── classification_example.py
│
├── requirements.txt
├── setup.py
└── README.md

## ⚙️ Installation

git clone <repo-url>
cd automated-feature-engineering-engine
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt

## Usage Example
python examples/classification_example.py

##📊 Benchmark
Run:
python experiments/benchmark.py

## 📈 Conclusion

Automated feature engineering significantly improves model performance
by creating informative features and selecting the most relevant ones.

## 🔮 Future Improvements
*Support for regression tasks
*Categorical encoders (target encoding)
*Parallel feature generation
*Feature importance visualization


