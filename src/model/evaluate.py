import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data.load_data import load_data, split_data
from src.model.train import MODEL_PATH


def metrics(y_true, probability, threshold):
    alerts = probability > threshold
    tn, fp, fn, tp = confusion_matrix(y_true, alerts, labels=[0, 1]).ravel()
    return {
        "detected": int(tp),
        "missed": int(fn),
        "false_alerts": int(fp),
        "true_negatives": int(tn),
        "recall_pct": round(100 * tp / (tp + fn), 2) if tp + fn else None,
        "precision_pct": round(100 * tp / (tp + fp), 2) if tp + fp else None,
        "accuracy_pct": round(100 * (tp + tn) / len(y_true), 2),
    }


def oof_scores(model, X, y, seed=42):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_predict(model, X, y, cv=folds, method="predict_proba")
    return pd.Series(scores[:, 1], index=X.index)


def evaluate(model, threshold, X, y):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = oof_scores(model, X, y)
    result = {}
    for number, (_, validation) in enumerate(folds.split(X, y), start=1):
        result[f"Fold {number}"] = metrics(y.iloc[validation], scores.iloc[validation], threshold)
    result["Pooled CV"] = metrics(y, scores, threshold)
    return result, scores


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_data(load_data())
    saved = joblib.load(MODEL_PATH)
    pipeline = saved["pipeline"]
    threshold = saved["alert_threshold"]
    report, scores = evaluate(pipeline, threshold, X_train, y_train)
    report["Test"] = metrics(y_test, pipeline.predict_proba(X_test)[:, 1], threshold)
    print(pd.DataFrame.from_dict(report, orient="index").to_string())
