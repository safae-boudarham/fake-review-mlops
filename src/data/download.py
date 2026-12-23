"""Obtain the original Ott et al. corpus and convert its text files to raw CSV."""
import argparse
from io import BytesIO
import hashlib
import logging
from pathlib import PurePosixPath
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

from src.config import configure_logging, load_params, output_path, project_path, sha256

logger = logging.getLogger(__name__)
COLUMNS = ["review_id", "text", "label", "polarity", "hotel", "fold", "source"]


def read_corpus(content):
    rows = []
    with ZipFile(BytesIO(content)) as archive:
        for member in sorted(archive.namelist()):
            parts = PurePosixPath(member).parts
            if len(parts) < 4 or not member.endswith(".txt"):
                continue
            polarity_dir, source, fold_dir, filename = parts[-4:]
            if polarity_dir not in ("positive_polarity", "negative_polarity"):
                continue
            if fold_dir not in [f"fold{i}" for i in range(1, 6)]:
                continue
            label = "deceptive" if source.startswith("deceptive_") else "truthful"
            if not source.startswith(("truthful_", "deceptive_")):
                raise ValueError(f"Unknown source: {source}")
            prefix, hotel, _ = PurePosixPath(filename).stem.split("_")
            if prefix != label[0]:
                raise ValueError(f"Inconsistent label: {member}")
            rows.append({
                "review_id": "/".join(parts[-4:]),
                "text": archive.read(member).decode("utf-8"),
                "label": label,
                "polarity": polarity_dir.split("_")[0],
                "hotel": hotel,
                "fold": int(fold_dir[4:]),
                "source": source,
            })
    df = pd.DataFrame(rows, columns=COLUMNS)
    counts = df.groupby(["label", "polarity", "fold"]).size()
    if len(df) != 1600 or len(counts) != 20 or not counts.eq(80).all():
        raise ValueError("Expected the complete v1.4 corpus: 20 groups of 80 reviews.")
    if df.review_id.duplicated().any() or df.hotel.nunique() != 20:
        raise ValueError("Unexpected review IDs or hotel count.")
    return df


def download(params, archive_path=None):
    settings = params["data"]
    target = project_path(settings["raw_path"])
    if target.exists():
        logger.info("Raw CSV already exists; not overwriting: %s", target)
        digest = sha256(target)
        if digest != settings["raw_csv_sha256"]:
            raise ValueError("Existing raw CSV does not match the verified corpus; restore or re-download it.")
        logger.info("Verified raw CSV SHA-256: %s", digest)
        return target
    if archive_path:
        content = project_path(archive_path).read_bytes()
    else:
        logger.info("Downloading %s", settings["source_url"])
        request = Request(settings["source_url"], headers={"User-Agent": "FakeReviewMLOps/1.0 (academic project)"})
        try:
            with urlopen(request, timeout=60) as response:
                content = response.read()
        except URLError as exc:
            raise RuntimeError("Download failed. Download the original ZIP in your browser and use --archive PATH.") from exc
    digest = hashlib.sha256(content).hexdigest()
    if digest != settings["source_sha256"]:
        raise ValueError("Archive SHA-256 differs from the verified original; check the source.")
    df = read_corpus(content)
    df.to_csv(output_path(settings["raw_path"]), index=False, encoding="utf-8", lineterminator="\n")
    if sha256(target) != settings["raw_csv_sha256"]:
        raise ValueError("Converted CSV hash is unexpected; check encoding and corpus version.")
    logger.info("Saved %d raw reviews to %s", len(df), target)
    logger.info("Archive SHA-256: %s | CSV SHA-256: %s", digest, sha256(target))
    return target


def main():
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Path to original op_spam_v1.4.zip if downloaded manually")
    args = parser.parse_args()
    download(load_params(), args.archive)


if __name__ == "__main__":
    main()
