"""Local inference contract to be reused by FastAPI in Week 5."""
import argparse
import json

import joblib
import sklearn

from src.config import load_params, project_path, sha256
from src.data.process import clean_text


def load_artifacts(params):
    cfg = params["model"]
    manifest = json.loads(project_path(cfg["manifest_path"]).read_text(encoding="utf-8"))
    model_path, vectorizer_path = project_path(cfg["artifact_path"]), project_path(cfg["preprocessor_path"])
    if manifest["sklearn_version"] != sklearn.__version__:
        raise ValueError("Artifact scikit-learn version mismatch. Install requirements or retrain.")
    if (sha256(model_path) != manifest["model_sha256"]
            or sha256(vectorizer_path) != manifest["preprocessor_sha256"]):
        raise ValueError("Artifact mismatch. Re-run feature engineering and training together.")
    # Load only trusted, locally generated files.
    model, vectorizer = joblib.load(model_path), joblib.load(vectorizer_path)
    return model, vectorizer


def predict_review(text, model, vectorizer):
    normalized = clean_text(text)
    if not normalized:
        raise ValueError("Review text must not be empty.")
    X = vectorizer.transform([normalized])
    if X.nnz == 0:
        raise ValueError("No known words in the review; prediction is not informative.")
    label = str(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]
    return {
        "label": label,
        "probabilities": {str(k): float(v) for k, v in zip(model.classes_, probabilities)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="English review text")
    args = parser.parse_args()
    model, vectorizer = load_artifacts(load_params())
    print(json.dumps(predict_review(args.text, model, vectorizer), indent=2))


if __name__ == "__main__":
    main()
