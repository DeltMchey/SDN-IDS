"""Public InSDN dataset loader with unified label binarization and Inf/NaN cleaning."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import pandas as pd

from sdn_ids.common.constants import FEATURE_COLUMNS

INSDN_CSV_FILES: Tuple[str, ...] = (
    "Normal_data.csv",
    "OVS.csv",
    "metasploitable-2.csv",
)

_BENIGN_LABELS = frozenset({"0", "0.0", "normal", "benign"})
_LOGGER = logging.getLogger("sdn_ids.training.dataset")


def binarize_label(value: object) -> int:
    """Map Normal/0/benign labels to 0 and all attack labels to 1."""
    normalized = str(value).strip().lower()
    return 0 if normalized in _BENIGN_LABELS else 1


def clean_insdn_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, unify Inf/NaN dropping, and binarize ``Label``."""
    required_cols = list(FEATURE_COLUMNS) + ["Label"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    cleaned = df[required_cols].copy()
    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)
    cleaned.dropna(inplace=True)
    cleaned["Label"] = cleaned["Label"].map(binarize_label).astype(int)
    cleaned.reset_index(drop=True, inplace=True)
    return cleaned


def load_insdn_dataset(data_dir: Union[str, Path] = ".") -> pd.DataFrame:
    """Load and clean the 3 public InSDN CSV files from ``data_dir``."""
    base_dir = Path(data_dir)
    frames = []
    for filename in INSDN_CSV_FILES:
        csv_path = base_dir / filename
        if not csv_path.is_file():
            raise FileNotFoundError(f"Required InSDN CSV not found: {csv_path}")
        frames.append(pd.read_csv(csv_path))

    raw_df = pd.concat(frames, ignore_index=True)
    cleaned = clean_insdn_dataframe(raw_df)
    _LOGGER.info(
        "Loaded InSDN dataset from %s: raw_rows=%d cleaned_rows=%d normal=%d attack=%d",
        base_dir,
        len(raw_df),
        len(cleaned),
        int((cleaned["Label"] == 0).sum()),
        int((cleaned["Label"] == 1).sum()),
        extra={
            "event": "dataset_loaded",
            "raw_rows": len(raw_df),
            "cleaned_rows": len(cleaned),
        },
    )
    return cleaned
