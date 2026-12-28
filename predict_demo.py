"""Load the saved pipeline without retraining."""
import argparse
from pathlib import Path
import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="G1 G2 studytime failures absences")
    parser.add_argument("values", type=int, nargs="*", default=[11, 9, 4, 0, 4])
    values = parser.parse_args().values
    bounds = [(0, 20), (0, 20), (1, 4), (0, 3), (0, 93)]
    if len(values) != 5 or any(not lo <= x <= hi for x, (lo, hi) in zip(values, bounds)):
        parser.error("Enter five integers in ranges 0-20, 0-20, 1-4, 0-3, 0-93.")
    model = joblib.load(Path(__file__).with_name("pipeline.joblib"))
    row = pd.DataFrame([values], columns=model.feature_names_in_)
    print(row.to_string(index=False))
    print("Prediction:", ["Fail", "Pass"][model.predict(row)[0]])
    fail, passed = model.predict_proba(row)[0]
    print(f"Fail: {fail:.2%} | Pass: {passed:.2%}")


if __name__ == "__main__":
    main()
