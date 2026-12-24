"""Split predefined corpus folds, fit TF-IDF only on training, save sparse features."""
import logging

import joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import configure_logging, load_params, output_path, project_path
from src.data.process import LABELS

logger = logging.getLogger(__name__)


def split_data(df, params):
    test_fold = params["data"]["test_fold"]
    text, target = params["features"]["text"], params["features"]["target"]
    train = df.loc[df.fold != test_fold].reset_index(drop=True)
    test = df.loc[df.fold == test_fold].reset_index(drop=True)
    if any(set(part[target]) != set(LABELS) for part in (train, test)):
        raise ValueError("Both classes must be present in both splits.")
    for column in ("review_id", text, "hotel"):
        if set(train[column]) & set(test[column]):
            raise ValueError(f"Train/test overlap: {column}")
    return train, test


def build_preprocessor(params):
    cfg = params["features"]["tfidf"]
    return TfidfVectorizer(
        ngram_range=tuple(cfg["ngram_range"]),
        min_df=cfg["min_df"],
        max_features=cfg["max_features"],
        lowercase=True,
        strip_accents="unicode",
    )


def run(params):
    paths = params["data"]
    text = params["features"]["text"]
    df = pd.read_csv(project_path(paths["cleaned_path"]))
    train, test = split_data(df, params)
    vectorizer = build_preprocessor(params)
    X_train = vectorizer.fit_transform(train[text])
    X_train = vectorizer.fit_transform(train[text])
    X_test = vectorizer.transform(test[text])
    train.to_csv(output_path(paths["train_path"]), index=False, lineterminator="\n")
    test.to_csv(output_path(paths["test_path"]), index=False, lineterminator="\n")
    save_npz(output_path(paths["train_features_path"]), X_train)
    save_npz(output_path(paths["test_features_path"]), X_test)
    joblib.dump(vectorizer, output_path(params["model"]["preprocessor_path"]))
    logger.info("Train matrix: %s | Test matrix: %s", X_train.shape, X_test.shape)
    logger.info("Saved split CSVs, sparse TF-IDF matrices, and preprocessor.pkl.")
    return train, test, X_train, X_test, vectorizer


def main():
    configure_logging()
    run(load_params())


if __name__ == "__main__":
    main()
