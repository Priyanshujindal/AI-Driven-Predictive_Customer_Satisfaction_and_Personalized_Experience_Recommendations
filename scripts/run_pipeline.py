#!/usr/bin/env python3
"""Run full pipeline: preprocess -> train."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=Path(__file__).resolve().parents[1])


def main() -> None:
    py = sys.executable
    run([py, "scripts/download_data.py"])
    run([py, "scripts/preprocess_data.py"])
    run([py, "scripts/train_models.py"])


if __name__ == "__main__":
    main()
