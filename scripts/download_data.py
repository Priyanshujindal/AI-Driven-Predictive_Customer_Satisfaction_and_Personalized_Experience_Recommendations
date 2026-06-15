#!/usr/bin/env python3
"""Download British Airways reviews dataset from Google Drive."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import gdown
import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_dataset(output_dir: str = "data/raw", config_path: str = "config.yaml") -> Path:
    cfg = load_config(config_path)
    file_id = cfg["data"]["google_drive_id"]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "ba_reviews_download.zip"
    gdown.download(f"https://drive.google.com/uc?id={file_id}", str(archive), quiet=False)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if name.endswith(".csv"):
                    zf.extract(name, out_dir)
                    target = out_dir / "british_airways_reviews.csv"
                    shutil.move(out_dir / name, target)
                    print(f"Extracted dataset to {target}")
                    return target
    target = out_dir / "british_airways_reviews.csv"
    shutil.move(archive, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/raw")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    download_dataset(args.output_dir, args.config)
