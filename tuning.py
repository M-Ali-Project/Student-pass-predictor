from sklearn.model_selection import GridSearchCV


def tune_pipeline(pipe, X_train, y_train):

    grid = GridSearchCV(
        pipe,
        {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__class_weight": [None, "balanced"],
        },
        cv=5,
        scoring="accuracy",
        error_score="raise"
    )

    grid.fit(X_train, y_train)

    return grid