"""Split train/test, build features and save them."""
import joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from src.config import load_params, output_path, project_path


def add_style_features(df, text):
    """Add 4 writing style features."""
    df = df.copy()
    words = df[text].str.lower().str.split()
    df["word_count"] = words.str.len()
    df["exclamations"] = df[text].str.count("!")
    df["upper_ratio"] = df[text].map(lambda t: sum(c.isupper() for c in t) / len(t))
    df["unique_word_ratio"] = words.map(lambda w: len(set(w)) / len(w))
    return df


def split_data(df, params):
    test_fold = params["data"]["test_fold"]
    train = df[df["fold"] != test_fold]
    test = df[df["fold"] == test_fold]
    return train, test


def build_preprocessor(params):
    tfidf = params["features"]["tfidf"]
    return ColumnTransformer(
        [
            ("tfidf", TfidfVectorizer(
                ngram_range=tuple(tfidf["ngram_range"]),
                min_df=tfidf["min_df"],
                max_features=tfidf.get("max_features"),
                sublinear_tf=tfidf.get("sublinear_tf", False),
            ), params["features"]["text"]),
            ("style", MinMaxScaler(clip=True), params["features"]["numerical"]),
        ],
        sparse_threshold=1.0,
    )


def run(params):
    paths = params["data"]
    text = params["features"]["text"]
    df = pd.read_csv(project_path(paths["cleaned_path"]))
    train, test = split_data(df, params)

    # Fit on train only
    preprocessor = build_preprocessor(params)
    X_train = preprocessor.fit_transform(add_style_features(train, text))
    X_test = preprocessor.transform(add_style_features(test, text))

    train.to_csv(output_path(paths["train_path"]), index=False)
    test.to_csv(output_path(paths["test_path"]), index=False)
    save_npz(output_path(paths["train_features_path"]), X_train.tocsr())
    save_npz(output_path(paths["test_features_path"]), X_test.tocsr())
    joblib.dump(preprocessor, output_path(params["model"]["preprocessor_path"]))
    print("Train:", X_train.shape, "| Test:", X_test.shape)


def main():
    run(load_params())


if __name__ == "__main__":
    main()