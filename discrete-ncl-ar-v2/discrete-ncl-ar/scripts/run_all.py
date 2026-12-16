#!/usr/bin/env python3
"""Run both Part 1 and Part 2 sequentially and archive all outputs into a ZIP."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    subprocess.run([sys.executable, "scripts/run_experiment.py", "--config", "configs/default.yaml"], check=True)
    subprocess.run([sys.executable, "scripts/run_noise_sweep.py", "--config", "configs/sweep.yaml"], check=True)
    archive = shutil.make_archive("discrete_ncl_all_results", "zip", "./outputs")
    print(f"Archived all experiment artifacts to: {Path(archive).resolve()}")


if __name__ == "__main__":
    main()
