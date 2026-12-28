import json
import joblib
import pandas as pd

from data import ROOT, FEATURES, load_and_split_data
from pipeline import build_pipeline
from tuning import tune_pipeline
from evaluate import evaluate_model


def main():

    X_train, X_test, y_train, y_test = load_and_split_data()

    pipe = build_pipeline()

    grid = tune_pipeline(pipe, X_train, y_train)

    best = grid.best_estimator_

    pd.DataFrame(grid.cv_results_).to_csv(
        ROOT / "cv_results.csv",
        index=False
    )

    evaluate_model(grid, X_test, y_test, len(X_train))

    joblib.dump(best, ROOT / "pipeline.joblib")

    params = {
        "features": FEATURES,
        "median": best["impute"].statistics_.tolist(),
        "mean": best["scale"].mean_.tolist(),
        "scale": best["scale"].scale_.tolist(),
        "weights": best["model"].coef_[0].tolist(),
        "bias": float(best["model"].intercept_[0]),
    }

    (ROOT / "web").mkdir(exist_ok=True)

    (ROOT / "web/model.json").write_text(
        json.dumps(params, indent=2, allow_nan=False),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()