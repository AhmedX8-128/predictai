from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data.load_data import PROJECT_ROOT, load_data, split_data
from src.data.preprocess import add_machine_features


MODEL_PATH = PROJECT_ROOT / "models" / "machine_failure_rf_v2.joblib"
ALERT_THRESHOLD = 0.30


def build_pipeline(version="v2"):
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), make_column_selector(dtype_include="number")),
        ("product", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])
    steps = []
    if version == "v2":
        steps.append(("features", FunctionTransformer(add_machine_features, validate=False)))

    if version == "logistic":
        estimator = LogisticRegression(max_iter=1000, random_state=15)
    elif version in {"v1", "v2"}:
        estimator = RandomForestClassifier(n_estimators=100, random_state=15)
    else:
        raise ValueError("Choose logistic, v1 or v2.")

    return Pipeline(steps + [("preprocess", preprocessing), ("predictor", estimator)])


def save_model(pipeline, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"pipeline": pipeline, "alert_threshold": ALERT_THRESHOLD}
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        joblib.dump(bundle, temporary, compress=3)
        temporary.replace(path)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_data(load_data())
    pipeline = build_pipeline().fit(X_train, y_train)
    save_model(pipeline)
    print("Saved:", MODEL_PATH)
