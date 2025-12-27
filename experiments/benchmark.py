import subprocess
import sys


def run_script(script_path):
    """
    Runs a Python script and captures output
    """
    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=True,
        text=True
    )
    return result.stdout.strip()


def main():
    print("========== BENCHMARK RESULTS ==========\n")

    raw_output = run_script("experiments/raw_features.py")
    engineered_output = run_script("experiments/engineered_features.py")

    print(raw_output)
    print(engineered_output)

    print("\n=======================================")


if __name__ == "__main__":
    main()
