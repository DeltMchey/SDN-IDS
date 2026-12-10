"""Evaluate an exported native LightGBM model bundle and generate diagnostic plots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve

from sdn_ids.common.config import load_config
from sdn_ids.common.logging import configure_logging
from sdn_ids.common.model_io import ModelBundle, load_model_bundle
from sdn_ids.training.dataset import load_insdn_dataset
from sdn_ids.training.pipeline import evaluate_predictions, split_dataset


def _plot_feature_importance(
    bundle: ModelBundle, output_dir: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    importance = bundle.booster.feature_importance(importance_type="gain")
    names = list(bundle.feature_columns)
    order = np.argsort(importance)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.barh([names[i] for i in order], [float(importance[i]) for i in order])
    ax.set_title("LightGBM Feature Importance (Gain)")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Flow Features")
    fig.tight_layout()
    out_file = output_dir / "fig1_feature_importance.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def _plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(int(cm[row, col])), ha="center", va="center")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal (0)", "Attack (1)"])
    ax.set_yticklabels(["Normal (0)", "Attack (1)"])
    ax.set_title("LightGBM Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    fig.tight_layout()
    out_file = output_dir / "fig2_confusion_matrix.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def _plot_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray, output_dir: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.plot(fpr, tpr, color="#d9534f", lw=2, label=f"LightGBM (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--")
    ax.set_xlim([-0.02, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    out_file = output_dir / "fig3_roc_curve.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def evaluate_bundle_and_plot(
    manifest_path: Union[str, Path],
    data_dir: Union[str, Path] = ".",
    output_dir: Union[str, Path] = ".",
    random_state: Optional[int] = None,
) -> Dict[str, Any]:
    """Load an already-trained native Booster bundle, evaluate on Holdout Test, and save plots."""
    bundle = load_model_bundle(manifest_path)
    effective_seed = random_state
    if effective_seed is None:
        manifest_seed = bundle.manifest.get("hyperparameters", {}).get("random_state")
        effective_seed = int(manifest_seed) if isinstance(manifest_seed, int) else 42

    df = load_insdn_dataset(data_dir)
    splits = split_dataset(
        df[list(bundle.feature_columns)],
        df["Label"].astype(int),
        random_state=effective_seed,
    )

    y_true = splits.y_test.to_numpy(dtype=int)
    y_prob = np.asarray(bundle.booster.predict(splits.X_test), dtype=float)
    y_pred = (y_prob >= bundle.decision_threshold).astype(int)
    metrics = evaluate_predictions(
        y_true, y_prob, decision_threshold=bundle.decision_threshold
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig1 = _plot_feature_importance(bundle, out_path)
    fig2 = _plot_confusion_matrix(y_true, y_pred, out_path)
    fig3 = _plot_roc_curve(y_true, y_prob, out_path)

    return {
        "metrics": metrics,
        "model_sha256": bundle.model_sha256,
        "plots": [str(fig1), str(fig2), str(fig3)],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdn-ids-eval",
        description="Evaluate exported native LightGBM model bundle and generate plots",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to JSON config file",
    )
    parser.add_argument(
        "--manifest",
        dest="manifest_path",
        default=None,
        help="Path to model_manifest.json",
    )
    parser.add_argument(
        "--data-dir",
        dest="data_dir",
        default=".",
        help="Directory containing InSDN CSV files",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=".",
        help="Directory to write evaluation PNG plots",
    )
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config_path)
    logger = configure_logging(
        level=cfg.logging.level,
        fmt=cfg.logging.format,
        logger_name="sdn_ids.tools.evaluate_plots",
    )

    manifest_path = (
        args.manifest_path
        if args.manifest_path is not None
        else cfg.inference.model_manifest_path
    )
    report = evaluate_bundle_and_plot(
        manifest_path=manifest_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        random_state=None,
    )
    logger.info(
        "Evaluation complete for model_sha256=%s",
        report["model_sha256"],
        extra={
            "event": "evaluation_completed",
            "metrics": report["metrics"],
            "plots": report["plots"],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
