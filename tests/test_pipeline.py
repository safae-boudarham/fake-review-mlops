"""Fast offline tests. Artificial texts are fixtures, never evaluation data."""
import copy
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from src.config import load_params
from src.data.process import clean_text, process_dataframe
from src.features.build_features import split_data, run as featurize
from src.models.train import run as train
from src.models.predict import load_artifacts, predict_review


def fixture():
    rows = []
    for fold, hotel in ((1, "hotel_a"), (5, "hotel_b")):
        for label, phrase in (("truthful", "room bed clean"), ("deceptive", "wonderful vacation perfect")):
            for i in range(4):
                token = f"trainword{i}" if fold == 1 else f"onlytestword{i}"
                rows.append({
                    "review_id": f"{fold}-{label}-{i}", "text": f"{phrase} {token}",
                    "label": label, "hotel": hotel, "fold": fold,
                    "polarity": "positive", "source": "fixture",
                })
    return pd.DataFrame(rows)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.params = load_params()

    def test_text_normalization(self):
        self.assertEqual(clean_text("  GREAT\nRoom  "), "great room")
        self.assertEqual(clean_text(None), "")

    def test_duplicates_and_empty_text(self):
        df = fixture()
        duplicate = df.iloc[[0]].copy()
        duplicate["review_id"] = "duplicate"
        duplicate["text"] = duplicate["text"].str.upper()
        blank = duplicate.copy()
        blank["review_id"], blank["text"] = "blank", "   "
        clean = process_dataframe(pd.concat([df, duplicate, blank]), self.params)
        self.assertEqual(len(clean), len(df))
        self.assertFalse(clean.text.duplicated().any())

    def test_conflicting_labels_rejected(self):
        df = fixture()
        row = df.iloc[[0]].copy()
        row["review_id"], row["label"] = "conflict", "deceptive"
        with self.assertRaises(ValueError):
            process_dataframe(pd.concat([df, row]), self.params)

    def test_split_has_no_overlap(self):
        df = process_dataframe(fixture(), self.params)
        tr, te = split_data(df, self.params)
        self.assertEqual(len(tr), 8)
        self.assertEqual(len(te), 8)
        self.assertFalse(set(tr.hotel) & set(te.hotel))
        self.assertFalse(set(tr.text) & set(te.text))

    def test_pipeline_and_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            p = copy.deepcopy(self.params)
            for section in ("data", "model", "reports"):
                for key, value in p[section].items():
                    if key.endswith("_path"):
                        p[section][key] = str(Path(directory) / value)
            clean_path = Path(p["data"]["cleaned_path"])
            clean_path.parent.mkdir(parents=True, exist_ok=True)
            process_dataframe(fixture(), p).to_csv(clean_path, index=False)
            _, _, X_train, X_test, vectorizer = featurize(p)
            self.assertEqual(X_train.shape[1], X_test.shape[1])
            self.assertFalse(any("onlytestword" in key for key in vectorizer.vocabulary_))
            metrics = train(p)
            self.assertTrue(all(0 <= value <= 1 for value in metrics.values()))
            model, vectorizer = load_artifacts(p)
            result = predict_review("CLEAN ROOM", model, vectorizer)
            self.assertIn(result["label"], ["truthful", "deceptive"])
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1)
            with self.assertRaises(ValueError):
                predict_review(" ", model, vectorizer)
            with self.assertRaises(ValueError):
                predict_review("zzzzzzzzz", model, vectorizer)
            # Mismatched/corrupted artifact must fail before deserialization.
            with open(p["model"]["artifact_path"], "ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                load_artifacts(p)


if __name__ == "__main__":
    unittest.main()
