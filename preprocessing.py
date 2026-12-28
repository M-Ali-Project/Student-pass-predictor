from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def preprocessing_steps():
    return [
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]