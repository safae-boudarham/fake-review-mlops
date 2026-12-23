"""Clean the raw data and persist cleaned.csv without editing the raw file."""
import logging
import unicodedata

import pandas as pd

from src.config import configure_logging, load_params, output_path, project_path

logger = logging.getLogger(__name__)
LABELS = ["truthful", "deceptive"]


def clean_text(text):
    """Deterministic normalization; also used for future prediction requests."""
    if not isinstance(text, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def process_dataframe(df, params):
    text, target = params["features"]["text"], params["features"]["target"]
    required = ["review_id", text, target, "polarity", "hotel", "fold", "source"]
    if not set(required).issubset(df.columns):
        raise ValueError(f"Required columns: {required}")
    df = df[required].copy()
    if df.review_id.duplicated().any():
        raise ValueError("Review IDs must be unique.")
    before = len(df)
    df = df.dropna(subset=required)
    df[target] = df[target].astype(str).str.strip().str.lower()
    if not set(df[target]).issubset(LABELS):
        raise ValueError("Unknown label.")
    df[text] = df[text].map(clean_text)
    df = df[df[text].str.contains(r"(?u)\b\w\w+\b", regex=True)].copy()
    df["fold"] = pd.to_numeric(df["fold"], errors="raise")
    if not df["fold"].isin(range(1, 6)).all():
        raise ValueError("Invalid fold.")
    df["fold"] = df["fold"].astype(int)
    if not df["polarity"].isin(["positive", "negative"]).all():
        raise ValueError("Invalid polarity.")
    if df.groupby(text)[target].nunique().gt(1).any():
        raise ValueError("Identical normalized reviews have conflicting labels.")
    # Remove exact normalized duplicates before splitting; prefer stable sorted ID.
    df = df.sort_values("review_id").drop_duplicates(subset=[text]).reset_index(drop=True)
    if df.empty or set(df[target]) != set(LABELS):
        raise ValueError("Cleaned dataset must contain both classes.")
    logger.info("Rows: %d raw, %d cleaned, %d removed", before, len(df), before - len(df))
    logger.info("Class counts: %s", df[target].value_counts().to_dict())
    return df


def run(params):
    df = pd.read_csv(project_path(params["data"]["raw_path"]))
    df = process_dataframe(df, params)
    df.to_csv(output_path(params["data"]["cleaned_path"]), index=False, lineterminator="\n")
    logger.info("Saved cleaned dataset.")
    return df


def main():
    configure_logging()
    run(load_params())


if __name__ == "__main__":
    main()
