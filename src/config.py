"""Shared project configuration and path helpers."""
from pathlib import Path
import hashlib
import json
import logging

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_params(path=None):
    with Path(path or ROOT / "params.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(value):
    """Resolve configured paths relative to project root, not current directory."""
    return ROOT / value


def output_path(value):
    path = project_path(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(value, path):
    output_path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def configure_logging():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
