"""Check the exported model and the stored outputs without tuning anything."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

root = Path(__file__).resolve().parent

pipe = joblib.load(root / "pipeline.joblib")

params = json.loads(
    (root / "model.json").read_text(encoding="utf-8")
)

assert list(pipe.feature_names_in_) == params["features"]

data = pd.read_csv(root / "student-mat.csv", sep=";")

X = data[params["features"]]

expected = pipe.predict_proba(X)[:, 1]

z = (
    ((X.to_numpy() - params["mean"]) / params["scale"])
    @ params["weights"] + params["bias"]
)

np.testing.assert_allclose(
    1 / (1 + np.exp(-z)),
    expected,
    atol=1e-12,
    rtol=0
)

test = pd.read_csv(root / "test_predictions.csv")

assert test.row_index.is_unique and len(test) == 79

np.testing.assert_allclose(
    test.pass_probability,
    expected[test.row_index],
    atol=1e-12
)

np.testing.assert_array_equal(
    test.predicted,
    expected[test.row_index] > 0.5
)

np.testing.assert_array_equal(
    test.actual,
    data.G3.iloc[test.row_index] >= 10
)

assert len(pd.read_csv(root / "cv_results.csv")) == 10

print("Verified all", len(X), "rows and", len(test), "stored test predictions.")

print(confusion_matrix(test.actual, test.predicted))
