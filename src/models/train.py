"""Train the configured review classifier, evaluate it and save the results."""
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import load_params, output_path, project_path, sha256, write_json
from src.data.process import LABELS


def get_model(params):
    cfg = params["train"]
    if cfg["model"] == "naive_bayes":
        return MultinomialNB(**cfg["naive_bayes"])
    if cfg["model"] == "logistic_regression":
        return LogisticRegression(random_state=cfg["random_state"], **cfg["logistic_regression"])
    if cfg["model"] == "linear_svc":
        return LinearSVC(random_state=cfg["random_state"], **cfg["linear_svc"])
    raise ValueError("Unknown model: " + cfg["model"])


def run(params):
    paths = params["data"]
    target = params["features"]["target"]

    # Load data
    y_train = pd.read_csv(project_path(paths["train_path"]))[target]
    y_test = pd.read_csv(project_path(paths["test_path"]))[target]
    X_train = load_npz(project_path(paths["train_features_path"]))
    X_test = load_npz(project_path(paths["test_features_path"]))

    # Train and evaluate
    model = get_model(params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label="deceptive"),
        "recall": recall_score(y_test, y_pred, pos_label="deceptive"),
        "f1": f1_score(y_test, y_pred, pos_label="deceptive"),
    }
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    # Save model and reports locally (the existing DVC/API artifacts).
    joblib.dump(model, output_path(params["model"]["artifact_path"]))
    write_json({
        "model_sha256": sha256(project_path(params["model"]["artifact_path"])),
        "preprocessor_sha256": sha256(project_path(params["model"]["preprocessor_path"])),
        "sklearn_version": sklearn.__version__,
        "n_features": X_train.shape[1],
        "labels": list(model.classes_),
    }, params["model"]["manifest_path"])
    write_json(metrics, params["reports"]["metrics_path"])
    write_json({"confusion_matrix_labels": LABELS, "confusion_matrix": cm.tolist()},
               params["reports"]["evaluation_path"])
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues")
    plt.savefig(output_path(params["reports"]["confusion_matrix_path"]))
    plt.close()

    # Track this classification run as well as retaining the local artifacts.
    # MLFLOW_TRACKING_URI can override the local development default.
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        params["model"].get("tracking_uri", "http://localhost:5000"),
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(params["model"].get("experiment_name", "fake-review-detection"))
    with mlflow.start_run(run_name=f"{params['train']['model']}_run"):
        mlflow.log_params({
            "model_type": params["train"]["model"],
            "random_state": params["train"]["random_state"],
            "n_train": X_train.shape[0],
            "n_test": X_test.shape[0],
            "n_features": X_train.shape[1],
            **{f"model.{key}": value for key, value in model.get_params().items()},
        })
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_artifact(
            str(project_path(params["model"]["preprocessor_path"])),
            artifact_path="preprocessor",
        )
        mlflow.log_artifact(str(project_path(params["model"]["manifest_path"])), artifact_path="reports")
        mlflow.log_artifact(str(project_path(params["reports"]["evaluation_path"])), artifact_path="reports")
        mlflow.log_artifact(str(project_path(params["reports"]["confusion_matrix_path"])), artifact_path="reports")
    print(metrics)


def main():
    run(load_params())


if __name__ == "__main__":
    main()
