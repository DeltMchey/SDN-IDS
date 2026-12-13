"""CLI entrypoint for leakage-free SDN-IDS model training (``sdn-ids-train``)."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from sdn_ids.common.config import load_config
from sdn_ids.common.logging import configure_logging
from sdn_ids.training.artifacts import (
    export_model_artifacts,
    verify_booster_equivalence,
)
from sdn_ids.training.dataset import load_insdn_dataset
from sdn_ids.training.pipeline import train_and_evaluate


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdn-ids-train",
        description="Train LightGBM IDS model without data leakage and export native artifacts",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to JSON config file",
    )
    parser.add_argument(
        "--data-dir",
        dest="data_dir",
        default=".",
        help="Directory containing Normal_data.csv, OVS.csv, metasploitable-2.csv",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=None,
        help="Directory to write model.txt and model_manifest.json",
    )
    parser.add_argument(
        "--verify-equivalence",
        action="store_true",
        help="Verify exported native Booster predictions match LGBMClassifier within atol=1e-12",
    )
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config_path)
    logger = configure_logging(
        level=cfg.logging.level,
        fmt=cfg.logging.format,
        logger_name="sdn_ids.training",
    )

    df = load_insdn_dataset(args.data_dir)
    result = train_and_evaluate(
        df,
        config=cfg.training,
        decision_threshold=cfg.inference.threshold_suspect,
        threshold_suspect=cfg.inference.threshold_suspect,
        threshold_block=cfg.inference.threshold_block,
    )
    out_dir = args.output_dir if args.output_dir is not None else cfg.training.output_dir
    model_path, manifest_path = export_model_artifacts(result, out_dir)
    logger.info(
        "Exported native artifacts: model=%s manifest=%s",
        model_path,
        manifest_path,
        extra={
            "event": "artifacts_exported",
            "model_path": str(model_path),
            "manifest_path": str(manifest_path),
        },
    )

    if args.verify_equivalence:
        max_diff = verify_booster_equivalence(
            result.classifier,
            manifest_path,
            result.splits.X_test,
            atol=1e-12,
        )
        logger.info(
            "Booster equivalence verified: max_abs_diff=%.3e",
            max_diff,
            extra={"event": "booster_equivalence_verified", "max_abs_diff": max_diff},
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
