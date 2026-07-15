"""Final EEG özelliklerinde participant-level eşlenmiş keşifsel analiz çalıştırır."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bbbd_eeg.config import load_config
from bbbd_eeg.eda import (
    DIFFERENCE_DIRECTION,
    aggregate_participants,
    aggregate_recordings,
    compute_experiment_feature_statistics,
    compute_paired_feature_statistics,
    feature_quality_summary,
    file_sha256,
    high_correlation_pairs,
    pair_task_recordings,
    validate_feature_table,
    write_csv_atomic,
    write_json_atomic,
)
from bbbd_eeg.feature_extraction import REGION_FEATURE_NAMES, REGION_ORDER, feature_names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Participant-level eşlenmiş BBBD EEG EDA.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--features", default=None)
    parser.add_argument("--metrics-dir", default="outputs/metrics")
    parser.add_argument("--figures-dir", default="outputs/figures")
    return parser


def _save_figure_atomic(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial" + path.suffix)
    try:
        figure.savefig(temporary, dpi=160, bbox_inches="tight", metadata={"Software": "Matplotlib"})
        os.replace(temporary, path)
    finally:
        plt.close(figure)
        if temporary.exists():
            temporary.unlink()


def _plot_participant_counts(windows: pd.DataFrame, path: Path) -> None:
    counts = (
        windows.groupby(["experiment", "condition"])["participant_key"]
        .nunique().unstack(fill_value=0).reindex(columns=["attentive", "distracted_dual_task"])
    )
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(counts.index))
    width = 0.36
    for offset, condition in zip((-width / 2, width / 2), counts.columns, strict=True):
        values = counts[condition].to_numpy()
        bars = axis.bar(x + offset, values, width, label=condition)
        axis.bar_label(bars, padding=3)
    axis.set_xticks(x, [f"Experiment {value}" for value in counts.index])
    axis.set_ylabel("Unique participant_key")
    axis.set_title("Participant coverage by experiment and condition")
    axis.legend(frameon=False)
    axis.set_ylim(0, max(counts.to_numpy().ravel()) * 1.2)
    _save_figure_atomic(figure, path)


def _plot_effect_heatmap(statistics: pd.DataFrame, path: Path) -> None:
    lookup = statistics.set_index("feature")["cohens_dz"]
    matrix = np.array([
        [float(lookup[f"{region}_{name}"]) for name in REGION_FEATURE_NAMES]
        for region in REGION_ORDER
    ])
    limit = max(float(np.max(np.abs(matrix))), 0.1)
    figure, axis = plt.subplots(figsize=(16, 5.5))
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_yticks(range(len(REGION_ORDER)), REGION_ORDER)
    axis.set_xticks(
        range(len(REGION_FEATURE_NAMES)),
        [name.replace("_", "\n") for name in REGION_FEATURE_NAMES],
        fontsize=8,
    )
    axis.set_title(f"Paired Cohen's dz ({DIFFERENCE_DIRECTION})")
    figure.colorbar(image, ax=axis, label="Cohen's dz")
    _save_figure_atomic(figure, path)


def _plot_correlation(correlation: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(15, 13))
    image = axis.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    positions = np.arange(0, len(correlation), 5)
    labels = [correlation.index[index] for index in positions]
    axis.set_xticks(positions, labels, rotation=90, fontsize=6)
    axis.set_yticks(positions, labels, fontsize=6)
    axis.set_title("Spearman correlation of participant-level paired differences")
    figure.colorbar(image, ax=axis, label="Spearman rho", shrink=0.8)
    _save_figure_atomic(figure, path)


def _select_top_features(statistics: pd.DataFrame, count: int = 10) -> pd.DataFrame:
    ranked = statistics.assign(
        absolute_effect=statistics["cohens_dz"].abs()
    ).sort_values(
        ["fdr_significant", "absolute_effect", "fdr_q_value", "feature"],
        ascending=[False, False, True, True], kind="mergesort",
    )
    return ranked.head(count).reset_index(drop=True)


def _plot_top_features(
    participants: pd.DataFrame, statistics: pd.DataFrame, path: Path
) -> pd.DataFrame:
    top = _select_top_features(statistics)
    data = [participants[f"difference_{name}"].to_numpy(float) for name in top["feature"]]
    figure, axis = plt.subplots(figsize=(12, 7))
    axis.boxplot(
        data, orientation="horizontal", showfliers=False, tick_labels=top["feature"]
    )
    for index, values in enumerate(data, start=1):
        offsets = np.linspace(-0.12, 0.12, values.size)
        axis.scatter(values, index + offsets, s=11, alpha=0.58, color="#2457a7")
    axis.axvline(0, color="black", linewidth=1, linestyle="--")
    axis.set_xlabel(f"Participant-level paired difference ({DIFFERENCE_DIRECTION})")
    axis.set_title("Largest paired effects; FDR status and effect size considered")
    labels = [
        f"{name}\n|dz|={abs(dz):.3f}, q={q:.3g}"
        for name, dz, q in zip(
            top["feature"], top["cohens_dz"], top["fdr_q_value"], strict=True
        )
    ]
    axis.set_yticks(range(1, len(labels) + 1), labels, fontsize=8)
    _save_figure_atomic(figure, path)
    return top


def _direction_reversals(experiment_statistics: pd.DataFrame) -> list[dict[str, Any]]:
    pivot = experiment_statistics.pivot(index="feature", columns="experiment", values="cohens_dz")
    rows = []
    if not {2, 3} <= set(pivot.columns):
        return rows
    for feature, values in pivot.iterrows():
        exp2, exp3 = float(values[2]), float(values[3])
        if exp2 * exp3 < 0:
            rows.append({
                "feature": feature,
                "experiment_2_cohens_dz": exp2,
                "experiment_3_cohens_dz": exp3,
                "minimum_absolute_experiment_effect": min(abs(exp2), abs(exp3)),
            })
    return sorted(
        rows,
        key=lambda row: (-row["minimum_absolute_experiment_effect"], row["feature"]),
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    settings = config["eda"]
    source = Path(args.features or settings["source_features"])
    source_hash_before = file_sha256(source)
    if source_hash_before != settings["source_sha256"]:
        raise ValueError("Final features.csv SHA-256 doğrulanmış kaynakla uyuşmuyor.")

    # 81k × 80 tablo bu aşamada belleğe sığar; daha büyük bir sinyal kopyası üretilmez.
    windows = pd.read_csv(source)
    validation = validate_feature_table(windows, expected_rows=81_152, expected_participants=58)
    if validation["feature_count"] != 65 or validation["nonfinite_feature_count"] != 0:
        raise ValueError("Final özellik şeması/sonluluk kontrolü başarısız.")
    features = feature_names()
    recordings = aggregate_recordings(windows, features)
    paired_tasks, unmatched = pair_task_recordings(recordings, features)
    participants = aggregate_participants(paired_tasks, features)
    if len(participants) != 58:
        raise ValueError(f"Ana birleşik analiz 58 participant_key içermeli: {len(participants)}")
    experiment_participants = {
        str(experiment): int(count)
        for experiment, count in participants.groupby("experiment")["participant_key"].nunique().items()
    }
    if experiment_participants != {"2": 30, "3": 28}:
        raise ValueError(f"Deney katılımcı sayıları beklenenden farklı: {experiment_participants}")

    statistics = compute_paired_feature_statistics(participants, settings, features)
    experiment_statistics = compute_experiment_feature_statistics(participants, settings, features)
    quality = feature_quality_summary(windows, participants, settings, features)
    correlation, correlation_pairs = high_correlation_pairs(
        participants, float(settings["high_correlation_threshold"]), features
    )
    quality_by_name = {row["feature"]: row for row in quality}
    statistics["participant_difference_outlier_count"] = statistics["feature"].map(
        lambda name: quality_by_name[name]["participant_difference_outlier_count"]
    )
    statistics["participant_difference_outlier_keys"] = statistics["feature"].map(
        lambda name: quality_by_name[name]["participant_difference_outlier_keys"]
    )
    statistics["very_low_variance"] = statistics["feature"].map(
        lambda name: quality_by_name[name]["very_low_variance"]
    )

    metrics = Path(args.metrics_dir)
    figures = Path(args.figures_dir)
    write_csv_atomic(recordings, metrics / "recording_feature_summary.csv")
    write_csv_atomic(paired_tasks, metrics / "paired_task_feature_summary.csv")
    write_csv_atomic(participants, metrics / "participant_feature_summary.csv")
    write_csv_atomic(statistics, metrics / "paired_feature_statistics.csv")
    write_csv_atomic(experiment_statistics, metrics / "experiment_feature_statistics.csv")
    write_csv_atomic(correlation_pairs, metrics / "high_correlation_feature_pairs.csv")

    _plot_participant_counts(windows, figures / "eda_class_participant_counts.png")
    _plot_effect_heatmap(statistics, figures / "eda_band_region_effect_heatmap.png")
    _plot_correlation(correlation, figures / "eda_feature_correlation_heatmap.png")
    top = _plot_top_features(participants, statistics, figures / "eda_top_paired_features.png")

    recording_distribution = (
        recordings.groupby(["experiment", "condition"]).size().unstack(fill_value=0)
    )
    window_distribution = (
        windows.groupby(["experiment", "condition"]).size().unstack(fill_value=0)
    )
    summary = {
        "source_features_sha256": source_hash_before,
        "analysis_configuration": {
            "difference_direction": DIFFERENCE_DIRECTION,
            "aggregation_hierarchy": ["window", "recording", "paired_task", "participant_key"],
            "pairing_keys": list(("experiment", "participant_key", "task")),
            "recording_identifier": "recording_key",
            "bootstrap_unit": "participant_key",
            "bootstrap_iterations": int(settings["bootstrap_iterations"]),
            "bootstrap_seed": int(settings["bootstrap_seed"]),
            "bootstrap_confidence_level": float(settings["confidence_level"]),
            "wilcoxon_test": "two-sided signed-rank",
            "wilcoxon_zero_method": str(settings["wilcoxon_zero_method"]),
            "all_zero_policy": "statistic=0, p=1, effects=0",
            "fdr_method": "Benjamini-Hochberg over 65 combined-analysis features",
            "fdr_alpha": float(settings["fdr_alpha"]),
            "correlation_method": "Spearman on participant-level paired differences",
            "high_correlation_threshold": float(settings["high_correlation_threshold"]),
        },
        "counts": {
            "windows": len(windows),
            "recordings": len(recordings),
            "paired_tasks": len(paired_tasks),
            "participants": len(participants),
            "participants_by_experiment": experiment_participants,
            "unmatched_pair_groups": len(unmatched),
        },
        "unmatched_pair_groups": unmatched,
        "window_counts_by_experiment_condition": {
            str(index): {str(key): int(value) for key, value in row.items()}
            for index, row in window_distribution.to_dict(orient="index").items()
        },
        "recording_counts_by_experiment_condition": {
            str(index): {str(key): int(value) for key, value in row.items()}
            for index, row in recording_distribution.to_dict(orient="index").items()
        },
        "feature_validation": validation,
        "very_low_variance_features": [row["feature"] for row in quality if row["very_low_variance"]],
        "participant_outlier_counts": {
            row["feature"]: row["participant_difference_outlier_count"]
            for row in quality if row["participant_difference_outlier_count"]
        },
        "fdr_significant_feature_count": int(statistics["fdr_significant"].sum()),
        "top_absolute_effect_features": top[[
            "feature", "cohens_dz", "rank_biserial_correlation", "fdr_q_value",
            "fdr_significant", "effect_direction",
        ]].to_dict(orient="records"),
        "experiment_direction_reversals": _direction_reversals(experiment_statistics),
        "high_correlation_feature_pair_count": len(correlation_pairs),
        "source_file_unchanged": file_sha256(source) == source_hash_before,
        "limitations": [
            "Overlapping windows were not treated as independent statistical observations.",
            "The analysis is exploratory and does not estimate model performance.",
            "Experiment-specific p-values are sensitivity summaries outside the primary FDR family.",
            "No feature selection, outlier deletion, winsorization, or standardization was applied.",
            "Future model feature selection must occur within training folds only.",
        ],
    }
    if not summary["source_file_unchanged"]:
        raise RuntimeError("EDA kaynak features.csv dosyasını değiştirdi.")
    write_json_atomic(summary, metrics / "eda_summary.json")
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
        "counts": summary["counts"],
        "fdr_significant_feature_count": summary["fdr_significant_feature_count"],
        "high_correlation_feature_pair_count": summary["high_correlation_feature_pair_count"],
        "source_file_unchanged": summary["source_file_unchanged"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
