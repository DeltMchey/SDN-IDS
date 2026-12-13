"""Native LightGBM model.txt + model_manifest.json export and equivalence verification."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import lightgbm as lgb
import numpy as np

from sdn_ids import __version__
from sdn_ids.common.constants import FEATURE_COLUMNS
from sdn_ids.common.model_io import (
    REQUIRED_MODEL_FORMAT,
    ModelIntegrityError,
    compute_file_sha256,
    load_model_bundle,
)
from sdn_ids.training.pipeline import TrainingResult


def export_model_artifacts(
    result: TrainingResult,
    output_dir: Union[str, Path],
    model_filename: str = "model.txt",
    manifest_filename: str = "model_manifest.json",
) -> Tuple[Path, Path]:
    """Export native LightGBM text booster and integrity-checked JSON manifest."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model_path = out_path / model_filename
    manifest_path = out_path / manifest_filename

    raw_best_iter = getattr(result.classifier, "best_iteration_", None)
    num_iteration = (
        int(raw_best_iter)
        if raw_best_iter is not None and int(raw_best_iter) > 0
        else None
    )
    result.classifier.booster_.save_model(str(model_path), num_iteration=num_iteration)
    model_sha256 = compute_file_sha256(model_path)

    manifest: Dict[str, Any] = {
        "schema_version": "2.0",
        "model_format": REQUIRED_MODEL_FORMAT,
        "model_file": model_filename,
        "model_sha256": model_sha256,
        "feature_columns": list(FEATURE_COLUMNS),
        "decision_threshold": float(result.decision_threshold),
        "threshold_suspect": float(result.threshold_suspect),
        "threshold_block": float(result.threshold_block),
        "preprocessing": {
            "feature_schema": "13_dim_insdn_biflow",
            "unidirectional_canonicalization": "swap_fwd_bwd_when_fwd_pkts_eq_0_and_bwd_pkts_gt_0",
            "inf_policy": "replace_with_nan_and_dropna",
            "label_binarization": "normal_or_0_or_benign_to_0_else_1",
            "split_ratio": {"train": 0.70, "val": 0.15, "test": 0.15},
            "smote_scope": "train_fold_only",
            "smote_backend": result.smote_backend,
        },
        "hyperparameters": dict(result.hyperparameters),
        "dataset": dict(result.dataset_summary),
        "metrics_val": {"roc_auc": float(result.val_roc_auc)},
        "metrics_test": dict(result.metrics_test),
        "drift_baseline": result.drift_baseline,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "lightgbm_version": getattr(lgb, "__version__", "unknown"),
        "sdn_ids_version": __version__,
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return model_path, manifest_path


def verify_booster_equivalence(
    clf: lgb.LGBMClassifier,
    manifest_path: Union[str, Path],
    X_test: Any,
    atol: float = 1e-12,
) -> float:
    """Verify native ``Booster`` predictions match ``LGBMClassifier.predict_proba`` within ``atol``."""
    bundle = load_model_bundle(manifest_path)
    clf_probs = np.asarray(clf.predict_proba(X_test)[:, 1], dtype=float)
    booster_probs = np.asarray(bundle.booster.predict(X_test), dtype=float)
    max_abs_diff = float(np.max(np.abs(clf_probs - booster_probs)))
    if max_abs_diff > atol:
        raise ModelIntegrityError(
            f"Booster equivalence check failed: max_abs_diff={max_abs_diff:.3e} > atol={atol:.3e}"
        )
    return max_abs_diff
