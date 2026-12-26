"""Clean the raw data and save cleaned.csv."""
import unicodedata

import pandas as pd

from src.config import load_params, output_path, project_path

LABELS = ["truthful", "deceptive"]


def clean_text(text):
    """Lowercase and remove extra spaces (used to find duplicates)."""
    if not isinstance(text, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def process_dataframe(df, params):
    text = params["features"]["text"]
    target = params["features"]["target"]

    # 1. Remove missing values
    df = df.dropna(subset=["review_id", text, target, "fold"]).copy()

    # 2. Check the labels
    df[target] = df[target].str.strip().str.lower()
    if not df[target].isin(LABELS).all():
        raise ValueError("Unknown label.")

    # 3. Remove empty texts and duplicates (the original text is kept)
    normalized = df[text].map(clean_text)
    df = df[(normalized != "") & ~normalized.duplicated()]

    return df.reset_index(drop=True)


def run(params):
    df = pd.read_csv(project_path(params["data"]["raw_path"]))
    df = process_dataframe(df, params)
    df.to_csv(output_path(params["data"]["cleaned_path"]), index=False)
    print("Cleaned rows:", len(df))
    return df


def main():
    run(load_params())


if __name__ == "__main__":
    main()