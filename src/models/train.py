"""Train logistic regression, evaluate on held-out data, save artifacts and metrics."""
import logging

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
)

from src.config import configure_logging, load_params, output_path, project_path, sha256, write_json
from src.data.process import LABELS

logger = logging.getLogger(__name__)


def get_model(params):
    cfg = params["train"]
    if cfg["model"] != "logistic_regression":
        raise ValueError("Week 1 supports logistic_regression only.")
    lr = cfg["logistic_regression"]
    return LogisticRegression(
        C=lr["C"], max_iter=lr["max_iter"], random_state=cfg["random_state"],
        solver=lr["solver"],
    )


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label="deceptive", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label="deceptive", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, pos_label="deceptive", zero_division=0)),
    }
    return metrics, y_pred


def load_features(params):
    paths, target = params["data"], params["features"]["target"]
    train = pd.read_csv(project_path(paths["train_path"]))
    test = pd.read_csv(project_path(paths["test_path"]))
    X_train = load_npz(project_path(paths["train_features_path"]))
    X_test = load_npz(project_path(paths["test_features_path"]))
    vectorizer = joblib.load(project_path(params["model"]["preprocessor_path"]))
    if X_train.shape != (len(train), len(vectorizer.vocabulary_)) or X_test.shape != (len(test), X_train.shape[1]):
        raise ValueError("Feature/label shapes disagree. Re-run feature engineering.")
    # Confirm current CSVs and transformer match the saved matrices in row order.
    text = params["features"]["text"]
    for X, frame in ((X_train, train), (X_test, test)):
        diff = X - vectorizer.transform(frame[text])
        if diff.nnz and not np.allclose(diff.data, 0, atol=1e-12):
            raise ValueError("Feature files are inconsistent. Re-run feature engineering.")
    return train, test, X_train, X_test, train[target], test[target]


def run(params):
    train, test, X_train, X_test, y_train, y_test = load_features(params)
    model = get_model(params)
    model.fit(X_train, y_train)
    metrics, y_pred = evaluate_model(model, X_test, y_test)
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    joblib.dump(model, output_path(params["model"]["artifact_path"]))
    manifest = {
        "model_sha256": sha256(project_path(params["model"]["artifact_path"])),
        "preprocessor_sha256": sha256(project_path(params["model"]["preprocessor_path"])),
        "sklearn_version": sklearn.__version__,
        "n_features": X_train.shape[1],
        "labels": list(model.classes_),
    }
    write_json(manifest, params["model"]["manifest_path"])
    write_json(metrics, params["reports"]["metrics_path"])
    evaluation = {
        "train_rows": len(train), "test_rows": len(test),
        "train_classes": y_train.value_counts().to_dict(),
        "test_classes": y_test.value_counts().to_dict(),
        "train_hotels": sorted(train.hotel.unique()), "test_hotels": sorted(test.hotel.unique()),
        "n_features": X_train.shape[1],
        "positive_label": "deceptive",
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_test, y_pred, labels=LABELS, output_dict=True, zero_division=0),
    }
    write_json(evaluation, params["reports"]["evaluation_path"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Fake Review Detection — held-out fold")
    fig.tight_layout()
    fig.savefig(output_path(params["reports"]["confusion_matrix_path"]), dpi=160)
    plt.close(fig)
    logger.info("Metrics: %s", {k: round(v, 4) for k, v in metrics.items()})
    logger.info("Confusion matrix (truthful, deceptive): %s", cm.tolist())
    logger.info("Saved model, artifact manifest, metrics and evaluation report.")
    return metrics


def main():
    configure_logging()
    run(load_params())


if __name__ == "__main__":
    main()
