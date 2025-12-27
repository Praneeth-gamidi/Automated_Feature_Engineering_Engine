import pandas as pd
from pathlib import Path
from datetime import datetime


def log_results(results_dict, results_path="results/experiment_results.csv"):
    results_file = Path(results_path)
    results_file.parent.mkdir(exist_ok=True)

    # add timestamp
    results_dict["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    df = pd.DataFrame([results_dict])

    if results_file.exists():
        df.to_csv(results_file, mode="a", header=False, index=False)
    else:
        df.to_csv(results_file, index=False)
