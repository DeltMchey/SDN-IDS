"""End-to-end tests for native LightGBM model_io, leakage-free training, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sdn_ids.common.config import TrainingConfig
from sdn_ids.common.constants import FEATURE_COLUMNS, LEGACY_6_FEATURE_COLUMNS
from sdn_ids.common.model_io import (
    ModelIntegrityError,
    UnsafeModelFormatError,
    compute_file_sha256,
    load_model_bundle,
    predict_features,
)


def _write_synthetic_insdn_csvs(data_dir: Path) -> None:
    import numpy as np
    import pandas as pd

    rng = np.random.RandomState(42)

    def _make_rows(n: int, is_attack: bool, label_val: object) -> pd.DataFrame:
        shift = 500.0 if is_attack else 10.0
        fwd_pkts = rng.uniform(5, 25, size=n) + (200.0 if is_attack else 0.0)
        bwd_pkts = np.zeros(n) if is_attack else rng.uniform(5, 25, size=n)
        fwd_len = rng.uniform(60, 500, size=n) + shift * 5
        bwd_len = np.zeros(n) if is_attack else rng.uniform(60, 500, size=n)
        data = {
            "Flow Duration": rng.uniform(100, 1000, size=n) + shift * 10,
            "Tot Fwd Pkts": fwd_pkts,
            "TotLen Fwd Pkts": fwd_len,
            "Flow Byts/s": rng.uniform(100, 5000, size=n) + shift * 20,
            "Flow Pkts/s": rng.uniform(1, 50, size=n) + (300.0 if is_attack else 0.0),
            "Pkt Len Mean": rng.uniform(40, 120, size=n) + (400.0 if is_attack else 0.0),
            "Tot Bwd Pkts": bwd_pkts,
            "TotLen Bwd Pkts": bwd_len,
            "Fwd Pkt Len Mean": fwd_len / fwd_pkts,
            "Bwd Pkt Len Mean": np.where(bwd_pkts > 0, bwd_len / np.maximum(1.0, bwd_pkts), 0.0),
            "Fwd Pkts/s": rng.uniform(1, 40, size=n) + (300.0 if is_attack else 0.0),
            "Bwd Pkts/s": np.zeros(n) if is_attack else rng.uniform(1, 40, size=n),
            "Down/Up Ratio": np.floor(bwd_pkts / fwd_pkts),
            "Label": [label_val] * n,
        }
        return pd.DataFrame(data)

    # Deliberately imbalanced: 40 Normal vs 160 Attack, plus Inf/NaN dirty rows
    normal_df = _make_rows(40, is_attack=False, label_val="Normal")
    dirty_inf = normal_df.iloc[[0]].copy()
    dirty_inf["Flow Byts/s"] = np.inf
    dirty_nan = normal_df.iloc[[1]].copy()
    dirty_nan["Pkt Len Mean"] = np.nan
    normal_df = pd.concat([normal_df, dirty_inf, dirty_nan], ignore_index=True)

    ovs_df = _make_rows(80, is_attack=True, label_val="DDoS")
    meta_df = _make_rows(80, is_attack=True, label_val="Probe")

    normal_df.to_csv(data_dir / "Normal_data.csv", index=False)
    ovs_df.to_csv(data_dir / "OVS.csv", index=False)
    meta_df.to_csv(data_dir / "metasploitable-2.csv", index=False)


def test_leakage_free_training_export_equivalence_and_eval_plots(tmp_path):
    from sdn_ids.tools.evaluate_plots import evaluate_bundle_and_plot
    from sdn_ids.training.artifacts import (
        export_model_artifacts,
        verify_booster_equivalence,
    )
    from sdn_ids.training.dataset import load_insdn_dataset
    from sdn_ids.training.pipeline import train_and_evaluate

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "artifacts"
    plot_dir = tmp_path / "plots"
    data_dir.mkdir()

    _write_synthetic_insdn_csvs(data_dir)
    df = load_insdn_dataset(data_dir)

    # 202 raw rows - 2 dirty (Inf, NaN) = 200 clean rows
    assert len(df) == 200
    assert list(df.columns) == list(FEATURE_COLUMNS) + ["Label"]
    assert int((df["Label"] == 0).sum()) == 40
    assert int((df["Label"] == 1).sum()) == 160

    cfg = TrainingConfig(random_state=42, n_estimators=20, learning_rate=0.1)
    result = train_and_evaluate(df, config=cfg)

    # Stratified 70 / 15 / 15 split: 140 / 30 / 30
    assert len(result.splits.X_train) == 140
    assert len(result.splits.X_val) == 30
    assert len(result.splits.X_test) == 30

    # SMOTE applied ONLY on Train fold -> balanced 112/112 = 224; Val/Test untouched
    assert len(result.X_train_resampled) == 224
    assert int((result.y_train_resampled == 0).sum()) == 112
    assert int((result.y_train_resampled == 1).sum()) == 112
    assert int((result.splits.y_val == 0).sum()) == 6
    assert int((result.splits.y_test == 0).sum()) == 6

    # Holdout Test metrics contract
    for metric_key in ("precision", "recall", "f1", "roc_auc", "fpr", "confusion_matrix"):
        assert metric_key in result.metrics_test

    # Native export & manifest contract
    model_path, manifest_path = export_model_artifacts(result, out_dir)
    assert model_path.is_file()
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in (
        "model_format",
        "model_file",
        "model_sha256",
        "feature_columns",
        "decision_threshold",
        "preprocessing",
        "hyperparameters",
        "dataset",
        "metrics_test",
        "created_at",
        "lightgbm_version",
        "sdn_ids_version",
    ):
        assert key in manifest

    # Native Booster load + SHA-256 verification + equivalence within atol=1e-12
    bundle = load_model_bundle(manifest_path)
    assert bundle.model_sha256 == compute_file_sha256(model_path)
    assert bundle.feature_columns == FEATURE_COLUMNS

    max_diff = verify_booster_equivalence(
        result.classifier, manifest_path, result.splits.X_test, atol=1e-12
    )
    assert max_diff <= 1e-12

    sample_row = result.splits.X_test.iloc[0].to_dict()
    label, prob = predict_features(bundle, sample_row)
    assert label in (0, 1)
    assert 0.0 <= prob <= 1.0

    # Evaluation tool loads exported bundle without retraining and saves all 3 plots
    eval_report = evaluate_bundle_and_plot(
        manifest_path=manifest_path,
        data_dir=data_dir,
        output_dir=plot_dir,
        random_state=42,
    )
    assert eval_report["model_sha256"] == bundle.model_sha256
    for plot_file in eval_report["plots"]:
        assert Path(plot_file).is_file()


def test_model_io_rejects_unsafe_formats_traversal_and_tampering(tmp_path):
    # 1) Reject .pkl and .joblib directly
    for ext in (".pkl", ".joblib"):
        bad_file = tmp_path / f"model{ext}"
        bad_file.write_bytes(b"fake")
        with pytest.raises(UnsafeModelFormatError):
            load_model_bundle(bad_file)

    # Create a valid dummy text model + manifest
    model_file = tmp_path / "model.txt"
    model_file.write_text("tree\nversion=v3\n", encoding="utf-8")
    good_sha = compute_file_sha256(model_file)
    base_manifest = {
        "model_format": "lightgbm_text",
        "model_file": "model.txt",
        "model_sha256": good_sha,
        "feature_columns": list(FEATURE_COLUMNS),
        "decision_threshold": 0.5,
    }

    # 2) Reject non-lightgbm_text model_format
    bad_fmt_manifest = tmp_path / "bad_fmt.json"
    bad_fmt_manifest.write_text(
        json.dumps({**base_manifest, "model_format": "pickle"}), encoding="utf-8"
    )
    with pytest.raises(UnsafeModelFormatError):
        load_model_bundle(bad_fmt_manifest, booster_loader=lambda p: object())

    # 3) Reject .pkl referenced inside manifest model_file
    bad_ext_manifest = tmp_path / "bad_ext.json"
    bad_ext_manifest.write_text(
        json.dumps({**base_manifest, "model_file": "evil.pkl"}), encoding="utf-8"
    )
    with pytest.raises(UnsafeModelFormatError):
        load_model_bundle(bad_ext_manifest, booster_loader=lambda p: object())

    # 4) Reject path traversal escaping manifest directory
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    traversal_manifest = sub_dir / "model_manifest.json"
    traversal_manifest.write_text(
        json.dumps({**base_manifest, "model_file": "../model.txt"}), encoding="utf-8"
    )
    with pytest.raises(ModelIntegrityError):
        load_model_bundle(traversal_manifest, booster_loader=lambda p: object())

    # 5) Reject tampered model.txt (SHA-256 mismatch)
    valid_manifest = tmp_path / "model_manifest.json"
    valid_manifest.write_text(json.dumps(base_manifest), encoding="utf-8")
    model_file.write_text("tree\nversion=v3\nTAMPERED\n", encoding="utf-8")
    with pytest.raises(ModelIntegrityError):
        load_model_bundle(valid_manifest, booster_loader=lambda p: object())

    # 6) Reject mismatched feature_columns and out-of-range decision_threshold
    model_file.write_text("tree\nversion=v3\n", encoding="utf-8")
    bad_cols = tmp_path / "bad_cols.json"
    bad_cols.write_text(
        json.dumps({**base_manifest, "feature_columns": ["Flow Duration"]}),
        encoding="utf-8",
    )
    with pytest.raises(ModelIntegrityError):
        load_model_bundle(bad_cols, booster_loader=lambda p: object())

    bad_thresh = tmp_path / "bad_thresh.json"
    bad_thresh.write_text(
        json.dumps({**base_manifest, "decision_threshold": 1.0}),
        encoding="utf-8",
    )
    with pytest.raises(ModelIntegrityError):
        load_model_bundle(bad_thresh, booster_loader=lambda p: object())

    # 7) Backward compatibility: explicit schema_version="1" loads legacy 6-dim manifests cleanly
    v1_manifest = tmp_path / "v1_manifest.json"
    v1_manifest.write_text(
        json.dumps(
            {
                **base_manifest,
                "schema_version": "1",
                "feature_columns": list(LEGACY_6_FEATURE_COLUMNS),
            }
        ),
        encoding="utf-8",
    )
    v1_bundle = load_model_bundle(v1_manifest, booster_loader=lambda p: object())
    assert v1_bundle.schema_version == "1"
    assert v1_bundle.feature_columns == LEGACY_6_FEATURE_COLUMNS
    assert v1_bundle.drift_baseline is None


def test_training_config_defaults_and_validation():
    from sdn_ids.common.config import load_config

    cfg = load_config(environ={}).training
    assert cfg.n_estimators == 600
    assert cfg.learning_rate == pytest.approx(0.05)
    assert cfg.num_leaves == 63
    assert cfg.max_depth == -1
    assert cfg.min_child_samples == 20
    assert cfg.subsample == pytest.approx(0.8)
    assert cfg.colsample_bytree == pytest.approx(0.8)
    assert cfg.reg_lambda == pytest.approx(1.0)
    assert cfg.early_stopping_rounds == 50

    # Valid boundary overrides
    valid = TrainingConfig(
        n_estimators=100,
        num_leaves=2,
        max_depth=-1,
        min_child_samples=1,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=0.0,
        early_stopping_rounds=0,
    )
    valid.validate()
    TrainingConfig(max_depth=6).validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth": 0},
        {"max_depth": -2},
        {"max_depth": True},
        {"num_leaves": 1},
        {"num_leaves": 0},
        {"min_child_samples": 0},
        {"subsample": 0.0},
        {"subsample": -0.5},
        {"subsample": 1.01},
        {"subsample": float("nan")},
        {"colsample_bytree": 0.0},
        {"colsample_bytree": 1.1},
        {"reg_lambda": -0.01},
        {"reg_lambda": float("inf")},
        {"early_stopping_rounds": -1},
    ],
)
def test_training_config_rejects_invalid_hyperparameters(kwargs):
    cfg = TrainingConfig(**kwargs)
    with pytest.raises(ValueError):
        cfg.validate()


def test_early_stopping_records_best_iteration_and_preserves_exact_booster_parity(tmp_path):
    from sdn_ids.training.artifacts import (
        export_model_artifacts,
        verify_booster_equivalence,
    )
    from sdn_ids.training.dataset import load_insdn_dataset
    from sdn_ids.training.pipeline import train_and_evaluate

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    _write_synthetic_insdn_csvs(data_dir)
    df = load_insdn_dataset(data_dir)
    # Inject deterministic label noise so validation binary_logloss rebounds and triggers early stopping
    noisy_df = df.copy()
    flip_idx = noisy_df.index[::7]
    noisy_df.loc[flip_idx, "Label"] = 1 - noisy_df.loc[flip_idx, "Label"]

    cfg = TrainingConfig(
        random_state=42,
        n_estimators=200,
        learning_rate=0.2,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        early_stopping_rounds=5,
    )
    result = train_and_evaluate(noisy_df, config=cfg)

    best_iter = result.classifier.best_iteration_
    assert best_iter is not None and 0 < best_iter < cfg.n_estimators
    assert result.hyperparameters["early_stopping_rounds"] == 5
    assert result.hyperparameters["best_iteration"] == int(best_iter)
    assert result.hyperparameters["subsample_freq"] == 1
    assert result.hyperparameters["max_depth"] == -1
    assert result.hyperparameters["num_leaves"] == 31
    assert result.hyperparameters["colsample_bytree"] == pytest.approx(0.8)
    assert result.hyperparameters["reg_lambda"] == pytest.approx(1.0)

    _, manifest_path = export_model_artifacts(result, out_dir)
    bundle = load_model_bundle(manifest_path)
    assert bundle.booster.num_trees() == int(best_iter)

    max_diff = verify_booster_equivalence(
        result.classifier, manifest_path, result.splits.X_test, atol=0.0
    )
    assert max_diff == 0.0

    # Disabling early stopping and subsample=1.0 sets subsample_freq=0 and trains all trees
    cfg_no_es = TrainingConfig(
        random_state=42,
        n_estimators=15,
        learning_rate=0.1,
        subsample=1.0,
        early_stopping_rounds=0,
    )
    res_no_es = train_and_evaluate(df, config=cfg_no_es)
    assert res_no_es.hyperparameters["early_stopping_rounds"] == 0
    assert res_no_es.hyperparameters["subsample_freq"] == 0
    assert "best_iteration" not in res_no_es.hyperparameters
