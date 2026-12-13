"""Safe native LightGBM model loading, integrity verification, and inference."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

from sdn_ids.common.constants import FEATURE_COLUMNS, LEGACY_6_FEATURE_COLUMNS

UNSAFE_MODEL_EXTENSIONS = (".pkl", ".pickle", ".joblib")
REQUIRED_MODEL_FORMAT = "lightgbm_text"


class UnsafeModelFormatError(ValueError):
    """Raised when attempting to load pickle/joblib or unsupported model formats."""


class ModelIntegrityError(ValueError):
    """Raised when model manifest, path boundary, SHA-256, or schema checks fail."""


@dataclass(frozen=True)
class ModelBundle:
    """Validated native LightGBM Booster bundle ready for inference."""

    booster: Any
    manifest: Dict[str, Any]
    feature_columns: Tuple[str, ...]
    decision_threshold: float
    model_sha256: str
    manifest_path: Path
    schema_version: str = "2.0"
    threshold_suspect: float = 0.50
    threshold_block: float = 0.85
    drift_baseline: Optional[Dict[str, Any]] = None


def compute_file_sha256(path: Union[str, Path]) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _check_not_unsafe_extension(path: Path, label: str) -> None:
    suffix = path.suffix.lower()
    if suffix in UNSAFE_MODEL_EXTENSIONS:
        raise UnsafeModelFormatError(
            f"Refusing to load unsafe serialized format ({suffix}) for {label}: {path}"
        )


def _is_within_directory(base_dir: Path, candidate: Path) -> bool:
    base_resolved = base_dir.resolve()
    cand_resolved = candidate.resolve()
    try:
        cand_resolved.relative_to(base_resolved)
        return cand_resolved != base_resolved
    except ValueError:
        return False


def _default_booster_loader(model_file_path: str) -> Any:
    import lightgbm as lgb

    return lgb.Booster(model_file=model_file_path)


def load_model_bundle(
    manifest_path: Union[str, Path],
    booster_loader: Optional[Callable[[str], Any]] = None,
) -> ModelBundle:
    """Load and verify a native LightGBM Booster from ``model_manifest.json``."""
    mpath = Path(manifest_path)
    _check_not_unsafe_extension(mpath, "manifest_path")

    if not mpath.is_file():
        raise ModelIntegrityError(f"Model manifest not found: {mpath}")

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelIntegrityError(f"Failed to parse model manifest {mpath}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ModelIntegrityError("Model manifest must be a JSON object")

    model_format = manifest.get("model_format")
    if model_format != REQUIRED_MODEL_FORMAT:
        raise UnsafeModelFormatError(
            f"Unsupported model_format {model_format!r}; only {REQUIRED_MODEL_FORMAT!r} is allowed"
        )

    model_file_raw = manifest.get("model_file")
    if not isinstance(model_file_raw, str) or not model_file_raw.strip():
        raise ModelIntegrityError("Manifest missing non-empty 'model_file'")

    model_file_rel = Path(model_file_raw)
    _check_not_unsafe_extension(model_file_rel, "model_file")
    if model_file_rel.is_absolute():
        raise ModelIntegrityError(
            f"Manifest 'model_file' must be relative to manifest directory, got {model_file_raw!r}"
        )

    manifest_dir = mpath.parent.resolve()
    model_path = (manifest_dir / model_file_rel).resolve()
    _check_not_unsafe_extension(model_path, "resolved model_path")
    if not _is_within_directory(manifest_dir, model_path):
        raise ModelIntegrityError(
            f"Path traversal detected: model_file {model_file_raw!r} escapes {manifest_dir}"
        )
    if not model_path.is_file():
        raise ModelIntegrityError(f"Model artifact file not found: {model_path}")

    expected_sha256 = manifest.get("model_sha256")
    if not isinstance(expected_sha256, str) or len(expected_sha256.strip()) != 64:
        raise ModelIntegrityError("Manifest 'model_sha256' must be a 64-char hex SHA-256 digest")

    actual_sha256 = compute_file_sha256(model_path)
    if actual_sha256.lower() != expected_sha256.strip().lower():
        raise ModelIntegrityError(
            f"Model SHA-256 mismatch for {model_path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    raw_columns = manifest.get("feature_columns")
    if not isinstance(raw_columns, list):
        raise ModelIntegrityError("Manifest 'feature_columns' must be a list of feature names")
    col_tuple = tuple(raw_columns)

    raw_schema = manifest.get("schema_version")
    if raw_schema is None:
        if col_tuple == FEATURE_COLUMNS:
            schema_version = "2.0"
        elif col_tuple == LEGACY_6_FEATURE_COLUMNS:
            schema_version = "1"
        else:
            raise ModelIntegrityError(
                f"Manifest 'feature_columns' must match 13-dim v2.0 or 6-dim v1 schema, got {raw_columns!r}"
            )
    elif raw_schema in (1, "1", "1.0"):
        schema_version = "1"
        if col_tuple != LEGACY_6_FEATURE_COLUMNS:
            raise ModelIntegrityError(
                f"Manifest v1 'feature_columns' must exactly match {list(LEGACY_6_FEATURE_COLUMNS)}, "
                f"got {raw_columns!r}"
            )
    elif raw_schema in ("2.0", "2"):
        schema_version = "2.0"
        if col_tuple != FEATURE_COLUMNS:
            raise ModelIntegrityError(
                f"Manifest v2.0 'feature_columns' must exactly match {list(FEATURE_COLUMNS)}, "
                f"got {raw_columns!r}"
            )
    else:
        raise ModelIntegrityError(
            f"Unsupported manifest 'schema_version': {raw_schema!r}; expected '1' or '2.0'"
        )

    threshold = manifest.get("decision_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not (0.0 < float(threshold) < 1.0)
    ):
        raise ModelIntegrityError(
            f"Manifest 'decision_threshold' must be a finite number in (0, 1), got {threshold!r}"
        )
    decision_threshold = float(threshold)

    raw_suspect = manifest.get("threshold_suspect", decision_threshold)
    if (
        isinstance(raw_suspect, bool)
        or not isinstance(raw_suspect, (int, float))
        or not math.isfinite(raw_suspect)
        or not (0.0 < float(raw_suspect) < 1.0)
    ):
        raise ModelIntegrityError(
            f"Manifest 'threshold_suspect' must be a finite number in (0, 1), got {raw_suspect!r}"
        )
    threshold_suspect = float(raw_suspect)

    if "threshold_block" in manifest:
        raw_block = manifest["threshold_block"]
        if (
            isinstance(raw_block, bool)
            or not isinstance(raw_block, (int, float))
            or not math.isfinite(raw_block)
            or not (threshold_suspect <= float(raw_block) < 1.0)
        ):
            raise ModelIntegrityError(
                "Manifest 'threshold_block' must satisfy threshold_suspect <= threshold_block < 1, "
                f"got {raw_block!r}"
            )
        threshold_block = float(raw_block)
    else:
        threshold_block = max(0.85, threshold_suspect)
        if threshold_block >= 1.0:
            threshold_block = threshold_suspect

    drift_baseline = manifest.get("drift_baseline")
    if drift_baseline is not None:
        if not isinstance(drift_baseline, dict) or not isinstance(
            drift_baseline.get("features"), dict
        ):
            raise ModelIntegrityError(
                "Manifest 'drift_baseline' must be a JSON object containing a 'features' mapping"
            )
        base_pos = drift_baseline.get("baseline_positive_rate")
        if (
            isinstance(base_pos, bool)
            or not isinstance(base_pos, (int, float))
            or not math.isfinite(base_pos)
            or not (0.0 <= float(base_pos) <= 1.0)
        ):
            raise ModelIntegrityError(
                "Manifest 'drift_baseline.baseline_positive_rate' must be a finite number in [0, 1]"
            )

    loader = _default_booster_loader if booster_loader is None else booster_loader
    booster = loader(str(model_path))

    return ModelBundle(
        booster=booster,
        manifest=manifest,
        feature_columns=col_tuple,
        decision_threshold=decision_threshold,
        model_sha256=actual_sha256,
        manifest_path=mpath.resolve(),
        schema_version=schema_version,
        threshold_suspect=threshold_suspect,
        threshold_block=threshold_block,
        drift_baseline=drift_baseline,
    )


def predict_features(
    bundle: ModelBundle, features_mapping: Mapping[str, Any]
) -> Tuple[int, float]:
    """Run binary prediction on a feature mapping and return ``(label, probability)``."""
    row = [float(features_mapping.get(col, 0.0)) for col in bundle.feature_columns]
    raw_pred = bundle.booster.predict([row])
    if isinstance(raw_pred, (list, tuple)) or (
        hasattr(raw_pred, "ndim") and raw_pred.ndim > 0
    ):
        prob = float(raw_pred[0])
    else:
        prob = float(raw_pred)
    label = 1 if prob >= bundle.decision_threshold else 0
    return label, prob
