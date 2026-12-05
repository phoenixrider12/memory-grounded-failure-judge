"""Where data, features and outputs live. Every location can be set with an environment variable; the defaults are
relative to the working directory (run the scripts from the repository root).

  DATA_ROOT      raw datasets as written by scripts/00_download.sh       default: datasets
                 (vifailback/, agibot/, botfails/BotFails/, robovad/RoboVAD/)
  FEATURE_ROOT   feature bank, one folder per dataset (BANK.md)            default: features
  FEATURE_CACHE  per-video feature cache written during extraction         default: .cache/features
  OUTPUT_ROOT    per-window outputs (runs/) and result tables (tables/)    default: outputs
"""

from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("DATA_ROOT", "datasets"))


def feature_root() -> Path:
    return Path(os.environ.get("FEATURE_ROOT", "features"))


def feature_cache() -> Path:
    return Path(os.environ.get("FEATURE_CACHE", ".cache/features"))


def output_root() -> Path:
    return Path(os.environ.get("OUTPUT_ROOT", "outputs"))


def runs_root() -> Path:
    """Per-window outputs of every scored run: <runs>/<experiment>/<task set>/<condition...>/<method>.*.parquet."""
    return output_root() / "runs"


def tables_root() -> Path:
    return output_root() / "tables"


def limit_threads(n: int = 1):
    """Cap BLAS threads before numpy is imported (the scripts run many single-threaded processes in parallel)."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, str(n))
