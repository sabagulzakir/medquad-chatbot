"""Download the official MedQuAD XML repository from GitHub."""

from __future__ import annotations

import argparse
import io
import logging
import shutil
import zipfile
from pathlib import Path

import requests

from src.config import get_settings

MEDQUAD_ZIP_URL = "https://github.com/abachaa/MedQuAD/archive/refs/heads/master.zip"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def download_medquad(target_dir: Path, force: bool = False) -> Path:
    """Download and extract the MedQuAD XML corpus into target_dir."""
    if target_dir.exists() and any(target_dir.rglob("*.xml")) and not force:
        logger.info("MedQuAD XML files already present at %s", target_dir)
        return target_dir

    if force and target_dir.exists():
        shutil.rmtree(target_dir)

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MedQuAD archive from %s ...", MEDQUAD_ZIP_URL)
    response = requests.get(MEDQUAD_ZIP_URL, timeout=120)
    response.raise_for_status()

    extract_root = target_dir.parent
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        archive.extractall(extract_root)

    extracted_folder = extract_root / "MedQuAD-master"
    if extracted_folder.exists():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        extracted_folder.rename(target_dir)

    xml_count = sum(1 for _ in target_dir.rglob("*.xml"))
    logger.info("Extracted %d XML files into %s", xml_count, target_dir)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the MedQuAD dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_settings().medquad_data_dir,
        help="Destination directory for MedQuAD XML files.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist.")
    args = parser.parse_args()
    download_medquad(args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
