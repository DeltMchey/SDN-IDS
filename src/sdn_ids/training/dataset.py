"""Public InSDN 13-dim dataset loader with unidirectional canonicalization and Inf/NaN cleaning."""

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

_SWAP_COLUMN_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("Tot Fwd Pkts", "Tot Bwd Pkts"),
    ("TotLen Fwd Pkts", "TotLen Bwd Pkts"),
    ("Fwd Pkt Len Mean", "Bwd Pkt Len Mean"),
    ("Fwd Pkts/s", "Bwd Pkts/s"),
)

_BENIGN_LABELS = frozenset({"0", "0.0", "normal", "benign"})
_LOGGER = logging.getLogger("sdn_ids.training.dataset")


def binarize_label(value: object) -> int:
    """Map Normal/0/benign labels to 0 and all attack labels to 1."""
    normalized = str(value).strip().lower()
    return 0 if normalized in _BENIGN_LABELS else 1


def canonicalize_unidirectional_flows(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Fix CICFlowMeter v3 inverted unidirectional records (``Tot Fwd Pkts == 0 and Tot Bwd Pkts > 0``)."""
    mask = (df["Tot Fwd Pkts"] == 0) & (df["Tot Bwd Pkts"] > 0)
    inverted_count = int(mask.sum())
    if inverted_count > 0:
        for fwd_col, bwd_col in _SWAP_COLUMN_PAIRS:
            fwd_vals = df.loc[mask, fwd_col].to_numpy(copy=True)
            bwd_vals = df.loc[mask, bwd_col].to_numpy(copy=True)
            df.loc[mask, fwd_col] = bwd_vals
            df.loc[mask, bwd_col] = fwd_vals
        df.loc[mask, "Down/Up Ratio"] = 0.0
    return df, inverted_count


def clean_insdn_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate 13-dim schema, drop Inf/NaN, canonicalize inverted unidirectional flows, and binarize Label."""
    required_cols = list(FEATURE_COLUMNS) + ["Label"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    cleaned = df[required_cols].copy()
    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)
    cleaned.dropna(inplace=True)

    cleaned, canonicalized_rows = canonicalize_unidirectional_flows(cleaned)
    cleaned["Label"] = cleaned["Label"].map(binarize_label).astype(int)
    cleaned.reset_index(drop=True, inplace=True)
    cleaned.attrs["unidirectional_canonicalized_rows"] = canonicalized_rows
    if canonicalized_rows > 0:
        _LOGGER.info(
            "Canonicalized %d inverted unidirectional CICFlowMeter rows (Fwd=0, Bwd>0)",
            canonicalized_rows,
            extra={
                "event": "unidirectional_flows_canonicalized",
                "canonicalized_rows": canonicalized_rows,
            },
        )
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
    canonicalized_rows = int(cleaned.attrs.get("unidirectional_canonicalized_rows", 0))
    _LOGGER.info(
        "Loaded InSDN dataset from %s: raw_rows=%d cleaned_rows=%d canonicalized=%d normal=%d attack=%d",
        base_dir,
        len(raw_df),
        len(cleaned),
        canonicalized_rows,
        int((cleaned["Label"] == 0).sum()),
        int((cleaned["Label"] == 1).sum()),
        extra={
            "event": "dataset_loaded",
            "raw_rows": len(raw_df),
            "cleaned_rows": len(cleaned),
            "canonicalized_rows": canonicalized_rows,
        },
    )
    return cleaned
