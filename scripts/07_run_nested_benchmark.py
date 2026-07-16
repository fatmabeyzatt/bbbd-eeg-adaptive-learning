"""İki-fold nested group-CV ve kontrollü RBF ölçeklenebilirlik benchmark'ı."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from bbbd_eeg.config import load_config
from bbbd_eeg.nested_benchmark import run_nested_engineering_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BBBD nested engineering benchmark.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--inner-output", default="outputs/metrics/nested_inner_results.csv")
    parser.add_argument("--outer-output", default="outputs/metrics/nested_outer_pilot_results.csv")
    parser.add_argument("--summary-output", default="outputs/metrics/nested_benchmark_summary.json")
    parser.add_argument("--rbf-output", default="outputs/metrics/rbf_scaling_benchmark.csv")
    parser.add_argument(
        "--predictions-output", default="outputs/predictions/nested_outer_pilot_predictions.csv"
    )
    parser.add_argument(
        "--candidate-figure", default="outputs/figures/nested_candidate_scores.png"
    )
    parser.add_argument("--rbf-figure", default="outputs/figures/rbf_scaling_runtime.png")
    return parser


def _save_figure(figure: plt.Figure, path: str | Path) -> None:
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


def _plot_candidates(summary: dict, path: str | Path) -> None:
    frame = pd.DataFrame(summary["candidate_summaries"])
    frame["label"] = frame["outer_fold"].astype(str) + " | " + frame["candidate_id"]
    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    for axis, (model_name, group) in zip(axes, frame.groupby("model_name", sort=True), strict=True):
        axis.bar(group["label"], group["mean_participant_macro_balanced_accuracy"])
        axis.set_title(f"{model_name}: inner participant-macro balanced accuracy")
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", rotation=35)
    figure.suptitle("Two-fold nested engineering benchmark; not final performance")
    _save_figure(figure, path)


def _plot_rbf(summary: dict, path: str | Path) -> None:
    frame = pd.DataFrame(summary["rbf_scaling_results"])
    completed = frame.loc[frame["status"] == "COMPLETED"]
    figure, axis = plt.subplots(figsize=(8, 5))
    if completed.empty:
        axis.text(0.5, 0.5, "No completed RBF fit", ha="center", va="center")
    else:
        axis.plot(completed["actual_train_size"], completed["fit_seconds"], marker="o")
    axis.set_xlabel("RBF training subset windows")
    axis.set_ylabel("Fit seconds")
    axis.set_title("RBF-SVM scalability check; not a performance comparison")
    _save_figure(figure, path)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        settings = load_config(args.config)["nested_benchmark"]
        summary = run_nested_engineering_benchmark(
            settings,
            inner_output=args.inner_output,
            outer_output=args.outer_output,
            rbf_output=args.rbf_output,
            predictions_output=args.predictions_output,
            summary_output=args.summary_output,
        )
        _plot_candidates(summary, args.candidate_figure)
        _plot_rbf(summary, args.rbf_figure)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps({
        "analysis_label": summary["analysis_label"],
        "selected_candidates": summary["selected_candidates"],
        "inner_fit_counts_by_model": summary["inner_fit_counts_by_model"],
        "participant_and_window_leakage_count": summary[
            "participant_and_window_leakage_count"
        ],
        "deterministic_output_hashes": summary["deterministic_output_hashes"],
        "source_files_unchanged": summary["source_files_unchanged"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
