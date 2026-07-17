"""Download the Kaggle credit-card-fraud dataset into ``data/raw``.

The module tries KaggleHub first and falls back to the Kaggle CLI. Credentials
are never committed. See README.md for authentication instructions.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
from pathlib import Path

from utils import configure_logging

LOGGER = logging.getLogger(__name__)
DATASET_SLUG = "mlg-ulb/creditcardfraud"
EXPECTED_FILE = "creditcard.csv"


def _copy_csv(source_dir: Path, output_path: Path) -> Path:
    candidates = list(source_dir.rglob(EXPECTED_FILE))
    if not candidates:
        raise FileNotFoundError(f"{EXPECTED_FILE} was not found under {source_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidates[0], output_path)
    return output_path


def download_with_kagglehub(output_path: Path) -> Path:
    """Download the dataset with KaggleHub."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("kagglehub is not installed") from exc
    LOGGER.info("Downloading %s with KaggleHub", DATASET_SLUG)
    downloaded = Path(kagglehub.dataset_download(DATASET_SLUG))
    return _copy_csv(downloaded, output_path)


def download_with_kaggle_cli(output_path: Path) -> Path:
    """Download the dataset with the Kaggle command-line client."""
    target_dir = output_path.parent / "_kaggle_download"
    target_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle", "datasets", "download", "-d", DATASET_SLUG,
        "-p", str(target_dir), "--unzip",
    ]
    LOGGER.info("Running Kaggle CLI download")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("The Kaggle CLI is not installed") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.strip() or "Kaggle CLI download failed") from exc
    return _copy_csv(target_dir, output_path)


def download_dataset(output_path: str | Path = "data/raw/creditcard.csv", source: str = "auto") -> Path:
    """Download the official CSV using the selected source."""
    output = Path(output_path)
    if output.exists() and output.stat().st_size > 0:
        LOGGER.info("Dataset already exists at %s", output)
        return output

    methods = {
        "kagglehub": [download_with_kagglehub],
        "kaggle-cli": [download_with_kaggle_cli],
        "auto": [download_with_kagglehub, download_with_kaggle_cli],
    }
    errors: list[str] = []
    for method in methods[source]:
        try:
            result = method(output)
            LOGGER.info("Saved dataset to %s", result)
            return result
        except Exception as exc:
            errors.append(f"{method.__name__}: {exc}")
            LOGGER.warning("%s failed: %s", method.__name__, exc)
    raise RuntimeError("Unable to download the dataset. " + " | ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/raw/creditcard.csv")
    parser.add_argument("--source", choices=["auto", "kagglehub", "kaggle-cli"], default="auto")
    args = parser.parse_args()
    configure_logging()
    download_dataset(args.output, args.source)


if __name__ == "__main__":
    main()
