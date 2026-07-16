"""İki outer LOSO fold'lu temel model mühendislik pilotunu çalıştırır."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bbbd_eeg.config import load_config
from bbbd_eeg.model_pilot import run_engineering_pilot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BBBD two-fold engineering model pilot.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--summary-output", default="outputs/metrics/model_pilot_summary.json")
    parser.add_argument("--metrics-output", default="outputs/metrics/model_pilot_metrics.csv")
    parser.add_argument(
        "--predictions-output", default="outputs/predictions/model_pilot_predictions.csv"
    )
    parser.add_argument("--figure-output", default="outputs/figures/model_pilot_runtime.png")
    return parser


def _plot_runtime(metrics_path: str | Path, output_path: str | Path) -> None:
    metrics = pd.read_csv(metrics_path)
    labels = [
        f"fold {fold}\n{name}" for fold, name in zip(
            metrics["pilot_outer_fold"], metrics["model_name"], strict=True
        )
    ]
    x = np.arange(len(metrics))
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.bar(x, metrics["fit_seconds"], label="fit")
    axis.bar(x, metrics["prediction_seconds"], bottom=metrics["fit_seconds"], label="prediction")
    axis.set_xticks(x, labels, rotation=25, ha="right")
    axis.set_ylabel("Seconds")
    axis.set_title("Engineering pilot runtime; not a final model comparison")
    axis.legend(frameon=False)
    output = Path(output_path)
    temporary = output.with_name(output.stem + ".partial" + output.suffix)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(temporary, dpi=160, bbox_inches="tight", metadata={"Software": "Matplotlib"})
        os.replace(temporary, output)
    finally:
        plt.close(figure)
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        summary = run_engineering_pilot(
            config["model_pilot"],
            predictions_output=args.predictions_output,
            metrics_output=args.metrics_output,
            summary_output=args.summary_output,
        )
        _plot_runtime(args.metrics_output, args.figure_output)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps({
        "analysis_label": summary["analysis_label"],
        "selected_outer_folds": [
            {
                "outer_fold": row["outer_fold"],
                "test_participant_key": row["test_participant_key"],
                "test_experiment": row["test_experiment"],
            }
            for row in summary["selected_outer_folds"]
        ],
        "deterministic_output_hashes": summary["deterministic_output_hashes"],
        "source_files_unchanged": summary["source_files_unchanged"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
