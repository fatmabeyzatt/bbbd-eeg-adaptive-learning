"""Model eğitmeden katılımcı-temelli değerlendirme fold manifestlerini oluşturur."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_protocol import (
    CROSS_COLUMNS,
    INNER_COLUMNS,
    OUTER_COLUMNS,
    build_cross_experiment_folds,
    build_inner_group_folds,
    build_outer_loso_folds,
    load_participant_metadata,
    validate_protocol,
    write_manifest_atomic,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BBBD participant-group evaluation protocol.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--features", default=None)
    parser.add_argument("--outer-output", default="data/metadata/outer_loso_folds.csv")
    parser.add_argument("--inner-output", default="data/metadata/inner_group_folds.csv")
    parser.add_argument(
        "--cross-output", default="data/metadata/cross_experiment_folds.csv"
    )
    parser.add_argument(
        "--summary-output", default="outputs/metrics/evaluation_protocol_summary.json"
    )
    parser.add_argument(
        "--figure-output", default="outputs/figures/evaluation_fold_balance.png"
    )
    return parser


def _write_json_atomic(payload: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    temporary = output.with_suffix(output.suffix + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def _plot_balance(validation: dict[str, Any], path: str | Path) -> None:
    rows = validation["inner_balance_by_outer_fold"]
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 5))
    for inner_fold, color in enumerate(colors):
        x = [row["outer_fold"] for row in rows]
        participant_counts = [row["folds"][inner_fold]["participant_count"] for row in rows]
        window_counts = [row["folds"][inner_fold]["window_count"] for row in rows]
        axes[0].plot(x, participant_counts, marker=".", linewidth=0.8, color=color, label=f"inner {inner_fold}")
        axes[1].plot(x, window_counts, marker=".", linewidth=0.8, color=color)
    axes[0].set_ylabel("Validation participants")
    axes[0].set_title("Deterministic inner-fold balance within each outer LOSO fold")
    axes[0].legend(ncol=5, frameon=False)
    axes[1].set_ylabel("Validation windows")
    axes[1].set_xlabel("Outer fold")
    output = Path(path)
    temporary = output.with_name(output.stem + ".partial" + output.suffix)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(temporary, dpi=160, bbox_inches="tight", metadata={"Software": "Matplotlib"})
        os.replace(temporary, output)
    finally:
        plt.close(figure)
        if temporary.exists():
            temporary.unlink()


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    settings = config["evaluation_protocol"]
    source = args.features or settings["source_features"]
    participants, source_summary = load_participant_metadata(
        source, str(settings["source_sha256"])
    )
    if source_summary != {
        "source_features_sha256": settings["source_sha256"],
        "window_count": 81_152,
        "feature_count": 65,
        "participant_count": 58,
        "class_counts": {"attentive": 40_576, "distracted_dual_task": 40_576},
    }:
        raise ValueError(f"Kaynak özellik sayımları doğrulanmış kapsamla uyuşmuyor: {source_summary}")
    protocol_version = str(settings["protocol_version"])
    source_hash = str(settings["source_sha256"])
    outer = build_outer_loso_folds(
        participants, protocol_version=protocol_version, source_sha256=source_hash
    )
    inner = build_inner_group_folds(
        participants,
        outer,
        protocol_version=protocol_version,
        source_sha256=source_hash,
        fold_count=int(settings["inner_folds"]),
        seed=int(settings["assignment_seed"]),
    )
    cross = build_cross_experiment_folds(
        participants, protocol_version=protocol_version, source_sha256=source_hash
    )
    if len(outer) != 58 or len(inner) != 3_306 or len(cross) != 2:
        raise ValueError(
            f"Fold manifest satır sayıları geçersiz: outer={len(outer)}, inner={len(inner)}, cross={len(cross)}"
        )
    validation = validate_protocol(
        participants, outer, inner, cross, inner_fold_count=int(settings["inner_folds"])
    )
    manifest_hashes = {
        "outer_loso_folds_sha256": write_manifest_atomic(outer, OUTER_COLUMNS, args.outer_output),
        "inner_group_folds_sha256": write_manifest_atomic(inner, INNER_COLUMNS, args.inner_output),
        "cross_experiment_folds_sha256": write_manifest_atomic(cross, CROSS_COLUMNS, args.cross_output),
    }
    experiment_distribution = {
        str(experiment): {
            "participant_count": int(len(group)),
            "window_count": int(group["window_count"].sum()),
        }
        for experiment, group in participants.groupby("experiment", sort=True)
    }
    summary = {
        "protocol_version": protocol_version,
        "source_features_sha256": source_hash,
        "source_validation": source_summary,
        "outer_fold_count": len(outer),
        "inner_fold_count_per_outer": int(settings["inner_folds"]),
        "inner_manifest_row_count": len(inner),
        "participant_count": len(participants),
        "experiment_distribution": experiment_distribution,
        "outer_fold_class_checks": {
            "all_test_participants_have_both_classes": validation[
                "all_outer_tests_have_both_classes"
            ],
            "test_participant_count_per_fold": 1,
            "train_participant_count_per_fold": 57,
        },
        "inner_group_leakage_checks": {
            "participant_leakage_count": validation["participant_leakage_count"],
            "outer_test_present_in_inner_count": 0,
            "each_development_participant_assigned_once": True,
            "all_validation_folds_have_both_classes": True,
            "both_experiments_present_when_possible": True,
        },
        "inner_balance": {
            "participant_count_range": validation["inner_participant_count_range"],
            "window_count_range": validation["inner_window_count_range"],
            "by_outer_fold": validation["inner_balance_by_outer_fold"],
        },
        "cross_experiment_stress_tests": {
            "analysis_label": "secondary_domain_generalization_stress_test",
            "folds": cross.to_dict(orient="records"),
            "test_domain_not_for_selection": True,
        },
        "metrics": {
            "primary": "participant_macro_balanced_accuracy",
            "primary_confidence_interval": {
                "method": "deterministic participant_key bootstrap",
                "iterations": int(settings["bootstrap_iterations"]),
                "confidence_level": float(settings["confidence_level"]),
                "seed": int(settings["bootstrap_seed"]),
            },
            "secondary": [
                "participant_macro_roc_auc", "participant_macro_macro_f1",
                "participant_macro_mcc", "pooled_window_balanced_accuracy",
                "pooled_roc_auc", "pooled_pr_auc", "recording_balanced_accuracy",
                "recording_roc_auc", "brier_score", "log_loss",
                "expected_calibration_error", "confusion_matrix",
            ],
            "abstention_coverage": "deferred",
        },
        "selection_policy": {
            "inner_primary_metric": "participant_macro_balanced_accuracy",
            "tie_breakers": [
                "lower_between_participant_performance_std",
                "simpler_model_or_hyperparameter",
                "deterministic_parameter_order",
            ],
            "outer_test_never_used_for_selection": True,
            "eda_not_used_for_feature_elimination": True,
            "initial_feature_count": 65,
        },
        "leakage_safety": {
            "scaler_fit": "current_training_fold_only",
            "imputation": "disabled_while_no_missing_values",
            "feature_selection": "inner_training_fold_only_if_later_enabled",
            "calibration": "group-disjoint outer-training OOF predictions only",
            "soft_voting_weights": "outer-training inner results only",
            "stacking_meta_model": "group-disjoint OOF predictions only",
            "stacking_in_sample_base_predictions_forbidden": True,
            "outer_test_for_calibration_or_ensemble_forbidden": True,
        },
        "manifest_sha256": manifest_hashes,
        "model_training_performed": False,
    }
    _write_json_atomic(summary, args.summary_output)
    _plot_balance(validation, args.figure_output)
    return summary


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    try:
        summary = run(parser.parse_args())
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps({
        "outer_fold_count": summary["outer_fold_count"],
        "inner_manifest_row_count": summary["inner_manifest_row_count"],
        "participant_leakage_count": summary["inner_group_leakage_checks"]["participant_leakage_count"],
        "manifest_sha256": summary["manifest_sha256"],
        "model_training_performed": summary["model_training_performed"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
