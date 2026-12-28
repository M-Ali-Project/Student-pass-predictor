import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data import ROOT


def evaluate_model(grid, X_test, y_test, n_train):

    best = grid.best_estimator_

    prob = best.predict_proba(X_test)[:, 1]

    pred = (prob > 0.5).astype(int)

    pd.DataFrame({
        "row_index": X_test.index,
        "actual": y_test.to_numpy(),
        "predicted": pred,
        "pass_probability": prob
    }).to_csv(
        ROOT / "test_predictions.csv",
        index=False
    )

    report = "\n".join([
        f"Train {n_train} | Test {len(X_test)}",

        f"Best settings: {grid.best_params_}",

        f"CV accuracy: {grid.best_score_:.4f}",

        f"Test accuracy: {accuracy_score(y_test, pred):.4f}",

        f"Always pass baseline: {y_test.mean():.4f}",

        "Rows actual, columns predicted. Order: fail, pass",

        str(confusion_matrix(y_test, pred)),

        classification_report(
            y_test,
            pred,
            target_names=["fail", "pass"],
            digits=4
        ),
    ])

    print(report)

    (ROOT / "results.txt").write_text(
        report,
        encoding="utf-8"
    )