"""Offline physically constrained adversarial robustness evaluator (``sdn-ids-robustness``)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from sdn_ids.common.config import ControllerConfig, load_config
from sdn_ids.common.constants import FEATURE_COLUMNS, MAX_TCP_PAYLOAD_BYTES
from sdn_ids.common.logging import configure_logging
from sdn_ids.common.model_io import load_model_bundle
from sdn_ids.controller.heuristics import HeuristicDefense
from sdn_ids.training.dataset import load_insdn_dataset
from sdn_ids.training.pipeline import split_dataset

DEFAULT_ALPHA_PAD_GRID: Tuple[float, ...] = (0.0, 64.0, 128.0, 256.0, 512.0)
DEFAULT_BETA_PACE_GRID: Tuple[float, ...] = (1.0, 1.5, 2.0, 5.0, 10.0)


def perturb_attack_features(
    X_attack: pd.DataFrame,
    alpha_pad: float,
    beta_pace: float,
    max_payload_bytes: float = MAX_TCP_PAYLOAD_BYTES,
) -> pd.DataFrame:
    """Apply physically realizable forward payload padding and rate stretching with full coupling."""
    if alpha_pad < 0.0:
        raise ValueError(f"alpha_pad must be >= 0, got {alpha_pad!r}")
    if beta_pace < 1.0:
        raise ValueError(f"beta_pace must be >= 1.0, got {beta_pace!r}")
    if max_payload_bytes <= 0.0:
        raise ValueError("max_payload_bytes must be positive")

    missing = [col for col in FEATURE_COLUMNS if col not in X_attack.columns]
    if missing:
        raise ValueError(f"X_attack missing required 13-dim columns: {missing}")

    p_fwd = np.maximum(0.0, X_attack["Tot Fwd Pkts"].to_numpy(dtype=float))
    orig_b_fwd = np.maximum(0.0, X_attack["TotLen Fwd Pkts"].to_numpy(dtype=float))
    p_bwd = np.maximum(0.0, X_attack["Tot Bwd Pkts"].to_numpy(dtype=float))
    b_bwd = np.maximum(0.0, X_attack["TotLen Bwd Pkts"].to_numpy(dtype=float))

    safe_p_fwd = np.where(p_fwd > 0.0, p_fwd, 1.0)
    safe_p_bwd = np.where(p_bwd > 0.0, p_bwd, 1.0)

    base_fwd_mean = np.where(p_fwd > 0.0, orig_b_fwd / safe_p_fwd, 0.0)
    new_fwd_mean = np.where(
        p_fwd > 0.0,
        np.minimum(float(max_payload_bytes), base_fwd_mean + float(alpha_pad)),
        0.0,
    )
    new_b_fwd = p_fwd * new_fwd_mean
    new_bwd_mean = np.where(p_bwd > 0.0, b_bwd / safe_p_bwd, 0.0)

    total_pkts = p_fwd + p_bwd
    safe_total_pkts = np.where(total_pkts > 0.0, total_pkts, 1.0)
    total_bytes = new_b_fwd + b_bwd
    new_pkt_len_mean = np.where(total_pkts > 0.0, total_bytes / safe_total_pkts, 0.0)

    orig_dur_us = np.maximum(0.0, X_attack["Flow Duration"].to_numpy(dtype=float))
    new_dur_us = orig_dur_us * float(beta_pace)
    new_dur_sec = new_dur_us / 1e6
    has_pos_dur = new_dur_sec > 0.0
    safe_dur_sec = np.where(has_pos_dur, new_dur_sec, 1.0)

    orig_total_bytes = orig_b_fwd + b_bwd
    safe_orig_bytes = np.where(orig_total_bytes > 0.0, orig_total_bytes, 1.0)
    byte_scale = np.where(orig_total_bytes > 0.0, total_bytes / safe_orig_bytes, 1.0)

    new_flow_byts_s = np.where(
        has_pos_dur,
        total_bytes / safe_dur_sec,
        (np.maximum(0.0, X_attack["Flow Byts/s"].to_numpy(dtype=float)) * byte_scale)
        / float(beta_pace),
    )
    new_flow_pkts_s = np.where(
        has_pos_dur,
        total_pkts / safe_dur_sec,
        np.maximum(0.0, X_attack["Flow Pkts/s"].to_numpy(dtype=float)) / float(beta_pace),
    )
    new_fwd_pkts_s = np.where(
        has_pos_dur,
        p_fwd / safe_dur_sec,
        np.maximum(0.0, X_attack["Fwd Pkts/s"].to_numpy(dtype=float)) / float(beta_pace),
    )
    new_bwd_pkts_s = np.where(
        has_pos_dur,
        p_bwd / safe_dur_sec,
        np.maximum(0.0, X_attack["Bwd Pkts/s"].to_numpy(dtype=float)) / float(beta_pace),
    )
    new_down_up = np.where(p_fwd > 0.0, np.floor(p_bwd / safe_p_fwd), 0.0)

    perturbed = pd.DataFrame(
        {
            "Flow Duration": new_dur_us,
            "Tot Fwd Pkts": p_fwd,
            "TotLen Fwd Pkts": new_b_fwd,
            "Flow Byts/s": new_flow_byts_s,
            "Flow Pkts/s": new_flow_pkts_s,
            "Pkt Len Mean": new_pkt_len_mean,
            "Tot Bwd Pkts": p_bwd,
            "TotLen Bwd Pkts": b_bwd,
            "Fwd Pkt Len Mean": new_fwd_mean,
            "Bwd Pkt Len Mean": new_bwd_mean,
            "Fwd Pkts/s": new_fwd_pkts_s,
            "Bwd Pkts/s": new_bwd_pkts_s,
            "Down/Up Ratio": new_down_up,
        }
    )
    return perturbed[list(FEATURE_COLUMNS)]


def _render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# SDN-IDS Constrained Adversarial Robustness Report",
        "",
        f"- **Model SHA-256**: `{report['model_sha256']}`",
        f"- **Holdout Attack Samples (`y_test == 1`)**: `{report['attack_test_samples']}`",
        f"- **Thresholds**: `suspect={report['threshold_suspect']:.2f}`, `block={report['threshold_block']:.2f}`",
        f"- **Payload Ceiling**: `{report['max_payload_bytes']:.0f} B/pkt`",
        f"- **Worst-Case Model-Only Evasion Rate**: `{report['worst_case_model_only_evasion_rate']:.4f}`",
        f"- **Worst-Case System Net Evasion Rate (Model + Tier 2)**: `{report['worst_case_system_defense_evasion_rate']:.4f}`",
        "",
        "## Perturbation Grid Results",
        "",
        "| alpha_pad (B/pkt) | beta_pace (x) | Max Fwd Len (B) | Model-Only Evasion | Block Evasion | Tier 2 Intercept | System Net Evasion |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in report["grid_results"]:
        lines.append(
            f"| {cell['alpha_pad']:.0f} | {cell['beta_pace']:.1f} | "
            f"{cell['max_fwd_pkt_len_mean']:.1f} | "
            f"{cell['model_only_evasion_rate']:.4f} | "
            f"{cell['model_block_evasion_rate']:.4f} | "
            f"{cell['tier2_intercept_rate']:.4f} | "
            f"{cell['system_defense_evasion_rate']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_adversarial_robustness(
    manifest_path: Union[str, Path],
    data_dir: Union[str, Path] = ".",
    output_dir: Union[str, Path] = ".",
    alpha_pad_grid: Sequence[float] = DEFAULT_ALPHA_PAD_GRID,
    beta_pace_grid: Sequence[float] = DEFAULT_BETA_PACE_GRID,
    controller_config: Optional[ControllerConfig] = None,
    random_state: Optional[int] = None,
    max_payload_bytes: float = MAX_TCP_PAYLOAD_BYTES,
) -> Dict[str, Any]:
    """Evaluate 2D constrained adversarial perturbations on Holdout Test attack flows and write reports."""
    bundle = load_model_bundle(manifest_path)
    if tuple(bundle.feature_columns) != FEATURE_COLUMNS:
        raise ValueError(
            "sdn-ids-robustness requires a 13-dimensional v2.0 model bundle"
        )

    ctrl_cfg = ControllerConfig() if controller_config is None else controller_config
    heuristics = HeuristicDefense(
        scan_window_sec=ctrl_cfg.scan_window_sec,
        sweep_dst_ip_threshold=ctrl_cfg.sweep_dst_ip_threshold,
        scan_port_threshold=ctrl_cfg.scan_port_threshold,
        max_tracker_entries=ctrl_cfg.max_scan_tracker_entries,
        tier2_slow_duration_sec=ctrl_cfg.tier2_slow_duration_sec,
        tier2_slow_avg_pkt_len=ctrl_cfg.tier2_slow_avg_pkt_len,
        tier2_slow_max_pkts_per_sec=ctrl_cfg.tier2_slow_max_pkts_per_sec,
    )

    effective_seed = random_state
    if effective_seed is None:
        manifest_seed = bundle.manifest.get("hyperparameters", {}).get("random_state")
        effective_seed = int(manifest_seed) if isinstance(manifest_seed, int) else 42

    df = load_insdn_dataset(data_dir)
    splits = split_dataset(
        df[list(FEATURE_COLUMNS)],
        df["Label"].astype(int),
        random_state=effective_seed,
    )

    attack_mask = splits.y_test.to_numpy(dtype=int) == 1
    X_attack = splits.X_test.loc[attack_mask].reset_index(drop=True)
    if len(X_attack) == 0:
        raise ValueError("Holdout test fold contains zero attack samples (y_test == 1)")

    threshold_suspect = float(bundle.threshold_suspect)
    threshold_block = float(bundle.threshold_block)

    grid_results: List[Dict[str, Any]] = []
    for alpha_pad in alpha_pad_grid:
        for beta_pace in beta_pace_grid:
            pert_df = perturb_attack_features(
                X_attack,
                alpha_pad=float(alpha_pad),
                beta_pace=float(beta_pace),
                max_payload_bytes=max_payload_bytes,
            )
            probs = np.asarray(bundle.booster.predict(pert_df), dtype=float)
            dur_secs = pert_df["Flow Duration"].to_numpy(dtype=float) / 1e6
            avg_lens = pert_df["Pkt Len Mean"].to_numpy(dtype=float)
            pkts_rates = pert_df["Flow Pkts/s"].to_numpy(dtype=float)

            tier2_caught = np.array(
                [
                    heuristics.is_slow_stealth_flow(
                        float(dur_secs[i]), float(avg_lens[i]), float(pkts_rates[i])
                    )
                    for i in range(len(pert_df))
                ],
                dtype=bool,
            )
            ml_caught = probs >= threshold_suspect
            ml_blocked = probs >= threshold_block
            system_caught = ml_caught | tier2_caught

            grid_results.append(
                {
                    "alpha_pad": float(alpha_pad),
                    "beta_pace": float(beta_pace),
                    "max_fwd_pkt_len_mean": float(
                        np.max(pert_df["Fwd Pkt Len Mean"].to_numpy(dtype=float))
                    ),
                    "mean_probability": float(np.mean(probs)),
                    "model_only_evasion_rate": float(np.mean(~ml_caught)),
                    "model_block_evasion_rate": float(np.mean(~ml_blocked)),
                    "tier2_intercept_rate": float(np.mean(tier2_caught)),
                    "system_defense_evasion_rate": float(np.mean(~system_caught)),
                }
            )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_file = out_path / "robustness_report.json"
    md_file = out_path / "robustness_report.md"

    report: Dict[str, Any] = {
        "schema_version": "2.0",
        "model_sha256": bundle.model_sha256,
        "attack_test_samples": int(len(X_attack)),
        "threshold_suspect": threshold_suspect,
        "threshold_block": threshold_block,
        "max_payload_bytes": float(max_payload_bytes),
        "alpha_pad_grid": [float(a) for a in alpha_pad_grid],
        "beta_pace_grid": [float(b) for b in beta_pace_grid],
        "worst_case_model_only_evasion_rate": max(
            c["model_only_evasion_rate"] for c in grid_results
        ),
        "worst_case_system_defense_evasion_rate": max(
            c["system_defense_evasion_rate"] for c in grid_results
        ),
        "grid_results": grid_results,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "json_report_path": str(json_file),
        "markdown_report_path": str(md_file),
    }

    json_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_file.write_text(_render_markdown_report(report), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdn-ids-robustness",
        description="Evaluate physically constrained adversarial evasion on Holdout Test attack flows",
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
        help="Path to v2.0 model_manifest.json",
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
        help="Directory to write robustness_report.json and robustness_report.md",
    )
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config_path)
    logger = configure_logging(
        level=cfg.logging.level,
        fmt=cfg.logging.format,
        logger_name="sdn_ids.tools.robustness",
    )
    manifest_path = (
        args.manifest_path
        if args.manifest_path is not None
        else cfg.inference.model_manifest_path
    )
    report = evaluate_adversarial_robustness(
        manifest_path=manifest_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        controller_config=cfg.controller,
    )
    logger.info(
        "Robustness evaluation complete: worst_model_evasion=%.4f worst_system_evasion=%.4f",
        report["worst_case_model_only_evasion_rate"],
        report["worst_case_system_defense_evasion_rate"],
        extra={
            "event": "robustness_evaluation_completed",
            "model_sha256": report["model_sha256"],
            "worst_case_model_only_evasion_rate": report[
                "worst_case_model_only_evasion_rate"
            ],
            "worst_case_system_defense_evasion_rate": report[
                "worst_case_system_defense_evasion_rate"
            ],
            "json_report_path": report["json_report_path"],
            "markdown_report_path": report["markdown_report_path"],
        },
    )
    return 0


__all__ = [
    "DEFAULT_ALPHA_PAD_GRID",
    "DEFAULT_BETA_PACE_GRID",
    "evaluate_adversarial_robustness",
    "main",
    "perturb_attack_features",
]


if __name__ == "__main__":
    raise SystemExit(main())
