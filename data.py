from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent

FEATURES = ["G1", "G2", "studytime", "failures", "absences"]


def load_and_split_data():
    data = pd.read_csv(ROOT / "student-mat.csv", sep=";")

    if not data["G3"].between(0, 20).all():
        raise ValueError("Missing or invalid final grade")

    X = data[FEATURES]
    y = (data["G3"] >= 10).astype(int)

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()

    print(f"Train {len(X_train)} | Test {len(X_test)}")
    print(f"Train: {(y_train == 0).sum()} fail, {y_train.sum()} pass")
    print(f"Test: {(y_test == 0).sum()} fail, {y_test.sum()} pass")