from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from preprocessing import preprocessing_steps


def build_pipeline():
    steps = preprocessing_steps()

    steps.append(
        ("model", LogisticRegression(max_iter=1000))
    )

    return Pipeline(steps)