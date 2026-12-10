"""Leakage-free Train/Val/Test split, train-only SMOTE, LightGBM training, and Holdout evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from sdn_ids.common.config import TrainingConfig
from sdn_ids.common.constants import FEATURE_COLUMNS

_LOGGER = logging.getLogger("sdn_ids.training.pipeline")


@dataclass
class DatasetSplits:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


@dataclass
class TrainingResult:
    classifier: lgb.LGBMClassifier
    splits: DatasetSplits
    X_train_resampled: pd.DataFrame
    y_train_resampled: pd.Series
    val_roc_auc: float
    metrics_test: Dict[str, Any]
    hyperparameters: Dict[str, Any]
    dataset_summary: Dict[str, Any]
    decision_threshold: float
    smote_backend: str


def split_dataset(
    X: pd.DataFrame, y: pd.Series, random_state: int = 42
) -> DatasetSplits:
    """Stratified 70% Train / 15% Val / 15% Holdout Test split."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=random_state,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp,
    )
    return DatasetSplits(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


def _numpy_smote_resample(
    X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42, k_neighbors: int = 5
) -> Tuple[pd.DataFrame, pd.Series]:
    """Deterministic k-NN linear-interpolation SMOTE fallback when imbalanced-learn is absent."""
    rng = np.random.RandomState(random_state)
    X_arr = X_train.to_numpy(dtype=float)
    y_arr = y_train.to_numpy(dtype=int)

    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) != 2 or counts[0] == counts[1]:
        return X_train.copy(), y_train.copy()

    minority_cls = classes[int(np.argmin(counts))]
    n_needed = int(np.max(counts) - np.min(counts))
    min_samples = X_arr[y_arr == minority_cls]
    n_min = len(min_samples)

    k = max(1, min(k_neighbors, n_min - 1))
    synthetic = np.empty((n_needed, X_arr.shape[1]), dtype=float)
    for idx in range(n_needed):
        base_idx = int(rng.randint(0, n_min))
        base = min_samples[base_idx]
        if n_min == 1:
            synthetic[idx] = base
            continue
        dists = np.linalg.norm(min_samples - base, axis=1)
        dists[base_idx] = np.inf
        nn_indices = np.argpartition(dists, k)[:k]
        neighbor = min_samples[int(rng.choice(nn_indices))]
        alpha = float(rng.uniform(0.0, 1.0))
        synthetic[idx] = base + alpha * (neighbor - base)

    X_res = np.vstack([X_arr, synthetic])
    y_res = np.concatenate([y_arr, np.full(n_needed, minority_cls, dtype=int)])
    return (
        pd.DataFrame(X_res, columns=list(X_train.columns)),
        pd.Series(y_res, name=y_train.name),
    )


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    resampler: Optional[Any] = None,
) -> Tuple[pd.DataFrame, pd.Series, str]:
    """Apply SMOTE strictly on the training fold."""
    if resampler is not None:
        X_res, y_res = resampler.fit_resample(X_train, y_train)
        return (
            pd.DataFrame(X_res, columns=list(X_train.columns)),
            pd.Series(y_res, name=y_train.name),
            type(resampler).__name__,
        )

    try:
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(random_state=random_state)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        return (
            pd.DataFrame(X_res, columns=list(X_train.columns)),
            pd.Series(y_res, name=y_train.name),
            "imblearn.SMOTE",
        )
    except ImportError:
        _LOGGER.warning(
            "imbalanced-learn is not installed; using built-in deterministic k-NN SMOTE fallback",
            extra={"event": "smote_fallback"},
        )
        X_res, y_res = _numpy_smote_resample(X_train, y_train, random_state=random_state)
        return X_res, y_res, "numpy_knn_smote_fallback"


def evaluate_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, decision_threshold: float = 0.5
) -> Dict[str, Any]:
    """Compute Holdout Test binary classification metrics including FPR and confusion matrix."""
    y_true_int = np.asarray(y_true, dtype=int)
    y_prob_flt = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_flt >= decision_threshold).astype(int)

    cm = confusion_matrix(y_true_int, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "precision": float(precision_score(y_true_int, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_int, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_int, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_int, y_prob_flt)),
        "fpr": fpr,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def train_and_evaluate(
    df: pd.DataFrame,
    config: Optional[TrainingConfig] = None,
    decision_threshold: float = 0.5,
    resampler: Optional[Any] = None,
) -> TrainingResult:
    """Run leakage-free 70/15/15 split, train-only SMOTE, LightGBM fit, and Holdout evaluation."""
    cfg = TrainingConfig() if config is None else config
    X = df[list(FEATURE_COLUMNS)]
    y = df["Label"].astype(int)

    splits = split_dataset(X, y, random_state=cfg.random_state)
    X_train_res, y_train_res, smote_backend = apply_smote(
        splits.X_train,
        splits.y_train,
        random_state=cfg.random_state,
        resampler=resampler,
    )

    hyperparameters: Dict[str, Any] = {
        "boosting_type": "gbdt",
        "objective": "binary",
        "learning_rate": float(cfg.learning_rate),
        "num_leaves": 31,
        "max_depth": 5,
        "n_estimators": int(cfg.n_estimators),
        "random_state": int(cfg.random_state),
        "n_jobs": 1,
        "verbose": -1,
    }

    clf = lgb.LGBMClassifier(**hyperparameters)
    clf.fit(X_train_res, y_train_res)

    val_prob = clf.predict_proba(splits.X_val)[:, 1]
    val_roc_auc = float(roc_auc_score(splits.y_val.to_numpy(dtype=int), val_prob))

    test_prob = clf.predict_proba(splits.X_test)[:, 1]
    metrics_test = evaluate_predictions(
        splits.y_test.to_numpy(dtype=int),
        test_prob,
        decision_threshold=decision_threshold,
    )

    dataset_summary = {
        "total_rows": int(len(df)),
        "train_rows_before_smote": int(len(splits.X_train)),
        "train_rows_after_smote": int(len(X_train_res)),
        "val_rows": int(len(splits.X_val)),
        "test_rows": int(len(splits.X_test)),
        "class_distribution_raw": {
            "normal_0": int((y == 0).sum()),
            "attack_1": int((y == 1).sum()),
        },
    }

    _LOGGER.info(
        "Training completed: val_auc=%.6f test_auc=%.6f test_f1=%.6f test_fpr=%.6f",
        val_roc_auc,
        metrics_test["roc_auc"],
        metrics_test["f1"],
        metrics_test["fpr"],
        extra={
            "event": "training_completed",
            "val_roc_auc": val_roc_auc,
            "metrics_test": metrics_test,
        },
    )

    return TrainingResult(
        classifier=clf,
        splits=splits,
        X_train_resampled=X_train_res,
        y_train_resampled=y_train_res,
        val_roc_auc=val_roc_auc,
        metrics_test=metrics_test,
        hyperparameters=hyperparameters,
        dataset_summary=dataset_summary,
        decision_threshold=float(decision_threshold),
        smote_backend=smote_backend,
    )
