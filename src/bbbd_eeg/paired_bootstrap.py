"""Deterministic participant-paired bootstrap for full soft-voting results."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    SignatureMismatchError,
    atomic_bytes,
    atomic_json,
    csv_row_count,
    file_sha256,
)


PROTOCOL = "paired_participant_soft_voting_bootstrap_v1"
SOURCE_MODE = "VERIFIED_FOLD_CHECKPOINT_METRICS"
FOLD_COUNT = 58
EXPECTED_CANONICAL_ROWS = 290
EXPECTED_RESULT_ROWS = 180

SOURCE_METHOD_MAPPING = {
    "selected_soft_voting": "selected_soft_voting",
    "exact_uniform_voting": "exact_uniform",
    "logistic_regression": "calibrated_lr",
    "linear_svm": "calibrated_linear_svm",
    "random_forest": "calibrated_rf",
}
METHOD_ORDER = (
    "selected_soft_voting",
    "exact_uniform",
    "calibrated_lr",
    "calibrated_linear_svm",
    "calibrated_rf",
)
SOURCE_METHOD_ORDER = tuple(SOURCE_METHOD_MAPPING)
METRIC_DIRECTIONS = {
    "brier": "lower_is_better",
    "log_loss": "lower_is_better",
    "ece": "lower_is_better",
    "roc_auc": "higher_is_better",
    "balanced_accuracy": "higher_is_better",
    "macro_f1": "higher_is_better",
    "mcc": "higher_is_better",
    "recording_brier": "lower_is_better",
    "recording_log_loss": "lower_is_better",
    "recording_ece": "lower_is_better",
    "recording_balanced_accuracy": "higher_is_better",
    "recording_roc_auc": "higher_is_better",
}
METRICS = tuple(METRIC_DIRECTIONS)
CANONICAL_COLUMNS = (
    "outer_fold", "participant_key", "experiment", "method_id",
    "source_method_id", "weight_id", *METRICS,
)
COMPARISONS = (
    ("selected_soft_voting_vs_calibrated_lr", "selected_soft_voting", "calibrated_lr"),
    ("exact_uniform_vs_calibrated_lr", "exact_uniform", "calibrated_lr"),
    ("selected_soft_voting_vs_exact_uniform", "selected_soft_voting", "exact_uniform"),
    ("selected_soft_voting_vs_calibrated_linear_svm", "selected_soft_voting", "calibrated_linear_svm"),
    ("selected_soft_voting_vs_calibrated_rf", "selected_soft_voting", "calibrated_rf"),
)
SCOPES = ("overall", "experiment_2", "experiment_3")
RESULT_COLUMNS = (
    "comparison_id", "candidate", "reference", "scope", "metric",
    "metric_direction", "analysis_role", "participant_count",
    "candidate_mean", "reference_mean", "raw_delta_mean", "raw_delta_median",
    "raw_delta_ci_lower", "raw_delta_ci_upper", "oriented_improvement",
    "oriented_ci_lower", "oriented_ci_upper", "candidate_better_count",
    "tie_count", "reference_better_count", "candidate_better_fraction",
    "bootstrap_resamples", "confidence_level", "seed", "ci_method",
    "decision_label",
)
HETEROGENEITY_COLUMNS = (
    "comparison_id", "metric", "experiment_2_participant_count",
    "experiment_3_participant_count", "experiment_2_raw_delta_mean",
    "experiment_3_raw_delta_mean", "experiment_3_minus_experiment_2",
    "ci_lower", "ci_upper", "bootstrap_resamples", "confidence_level",
    "seed", "ci_method", "decision_label",
)


def _canonical_json_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bootstrap_config_sha256(settings: dict[str, Any]) -> str:
    return _canonical_json_hash(settings)


def _csv_bytes(rows: Iterable[dict[str, Any]], columns: Iterable[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=list(columns), lineterminator="\n", extrasaction="raise"
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _paths() -> dict[str, Path]:
    return {
        "source": Path("outputs/metrics/soft_voting_bootstrap_source_metrics.csv"),
        "comparisons": Path("outputs/metrics/soft_voting_bootstrap_comparisons.csv"),
        "heterogeneity": Path("outputs/metrics/soft_voting_bootstrap_heterogeneity.csv"),
        "summary": Path("outputs/metrics/soft_voting_bootstrap_summary.json"),
        "forest": Path("outputs/figures/soft_voting_bootstrap_forest.png"),
        "complete": Path("outputs/checkpoints/soft_voting_bootstrap_complete.json"),
    }


def _experiment_from_participant(participant_key: str) -> int:
    match = re.fullmatch(r"exp([23])_.+", participant_key)
    if match is None:
        raise CorruptCheckpointError(
            f"CORRUPT_CHECKPOINT: participant_key deney biçimi geçersiz: {participant_key}"
        )
    return int(match.group(1))


def _validate_fold_comparisons(
    payload: dict[str, Any], marker: dict[str, Any], fold: int,
) -> list[dict[str, Any]]:
    participant = str(marker.get("test_participant_key", ""))
    if (
        marker.get("completion_status") != "COMPLETE"
        or int(marker.get("outer_fold", -1)) != fold
        or int(payload.get("outer_fold", -1)) != fold
        or str(payload.get("test_participant_key", "")) != participant
    ):
        raise CorruptCheckpointError(
            f"CORRUPT_CHECKPOINT: fold/participant metadata uyuşmazlığı: {fold}"
        )
    comparisons = payload.get("comparisons")
    if not isinstance(comparisons, list) or len(comparisons) != len(METHOD_ORDER):
        raise CorruptCheckpointError(
            f"CORRUPT_CHECKPOINT: fold {fold} tam beş yöntem içermiyor"
        )
    source_ids = [str(row.get("comparison_id", "")) for row in comparisons]
    if len(set(source_ids)) != len(source_ids):
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: duplicate method: fold {fold}")
    if set(source_ids) != set(SOURCE_METHOD_MAPPING):
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: yöntem kümesi: fold {fold}")

    by_source = {str(row["comparison_id"]): row for row in comparisons}
    experiment = _experiment_from_participant(participant)
    rows: list[dict[str, Any]] = []
    for source_method in SOURCE_METHOD_ORDER:
        source = by_source[source_method]
        if (
            int(source.get("outer_fold", -1)) != fold
            or str(source.get("test_participant_key", "")) != participant
        ):
            raise CorruptCheckpointError(
                f"CORRUPT_CHECKPOINT: comparison metadata uyuşmazlığı: fold {fold}"
            )
        metrics = {name: float(source[name]) for name in METRICS}
        if not np.isfinite(np.asarray(list(metrics.values()), dtype=float)).all():
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: sonlu olmayan metrik: fold {fold}")
        rows.append({
            "outer_fold": fold,
            "participant_key": participant,
            "experiment": experiment,
            "method_id": SOURCE_METHOD_MAPPING[source_method],
            "source_method_id": source_method,
            "weight_id": str(source.get("weight_id", "")),
            **metrics,
        })
    return rows


def _read_fold_metrics(
    checkpoint_root: Path,
    fold: int,
    expected_marker_hash: str,
    expected_run_signature: str,
) -> tuple[list[dict[str, Any]], str]:
    root = checkpoint_root / f"fold_{fold:03d}"
    marker_path = root / "complete.json"
    metrics_path = root / "ensemble_metrics.json"
    if not marker_path.is_file() or not metrics_path.is_file():
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: fold dosyası eksik: {fold}")
    if file_sha256(marker_path) != expected_marker_hash:
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: fold marker hash: {fold}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("full_soft_voting_run_signature") != expected_run_signature:
        raise SignatureMismatchError(f"SIGNATURE_MISMATCH: full soft-voting fold {fold}")
    metrics_hash = file_sha256(metrics_path)
    if marker.get("file_sha256", {}).get("ensemble_metrics.json") != metrics_hash:
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: ensemble_metrics hash: {fold}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return _validate_fold_comparisons(payload, marker, fold), metrics_hash


def _crosscheck_selected(
    canonical: pd.DataFrame, settings: dict[str, Any]
) -> dict[str, Any]:
    path = Path(settings["selected_metrics_crosscheck"])
    if file_sha256(path) != settings["selected_metrics_crosscheck_sha256"]:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: selected metrics cross-check hash")
    selected = canonical.loc[canonical["method_id"] == "selected_soft_voting"].copy()
    reference = pd.read_csv(path)
    if len(reference) != FOLD_COUNT or len(selected) != FOLD_COUNT:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: selected cross-check satır sayısı")
    if set(reference["comparison_id"].astype(str)) != {"selected_soft_voting"}:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: selected cross-check yöntem içeriği")
    reference = reference.sort_values("outer_fold", kind="mergesort").reset_index(drop=True)
    selected = selected.sort_values("outer_fold", kind="mergesort").reset_index(drop=True)
    participant_column = "test_participant_key"
    exact_ok = (
        reference["outer_fold"].astype(int).tolist() == selected["outer_fold"].astype(int).tolist()
        and reference[participant_column].astype(str).tolist()
        == selected["participant_key"].astype(str).tolist()
    )
    derived_experiment = reference[participant_column].astype(str).map(_experiment_from_participant)
    exact_ok = exact_ok and derived_experiment.tolist() == selected["experiment"].astype(int).tolist()
    tolerance = float(settings["float_validation_tolerance"])
    if not exact_ok:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: selected cross-check anahtarları")
    for metric in METRICS:
        if not np.allclose(
            reference[metric].to_numpy(float), selected[metric].to_numpy(float),
            rtol=0.0, atol=tolerance,
        ):
            raise CorruptCheckpointError(
                f"CORRUPT_CHECKPOINT: selected cross-check metrik uyuşmazlığı: {metric}"
            )
    return {
        "path": path.as_posix(), "sha256": file_sha256(path),
        "row_count": len(reference), "scientific_fields_equal": True,
    }


def _crosscheck_summary(
    canonical: pd.DataFrame, settings: dict[str, Any]
) -> dict[str, Any]:
    path = Path(settings["full_soft_voting_summary"])
    if file_sha256(path) != settings["full_soft_voting_summary_sha256"]:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full soft-voting summary hash")
    summary = json.loads(path.read_text(encoding="utf-8"))
    tolerance = float(settings["float_validation_tolerance"])
    checked = 0
    for source_method, method_id in SOURCE_METHOD_MAPPING.items():
        rows = canonical.loc[canonical["method_id"] == method_id]
        expected = summary["participant_macro"][source_method]
        for metric in METRICS:
            actual = float(rows[metric].mean())
            if not np.isclose(actual, float(expected[metric]), rtol=0.0, atol=tolerance):
                raise CorruptCheckpointError(
                    f"CORRUPT_CHECKPOINT: summary ortalaması uyuşmazlığı: {method_id}/{metric}"
                )
            checked += 1
    rounded_expectations = {
        ("selected_soft_voting", "brier"): 0.241977,
        ("selected_soft_voting", "log_loss"): 0.677089,
        ("selected_soft_voting", "ece"): 0.102338,
        ("selected_soft_voting", "roc_auc"): 0.647116,
        ("selected_soft_voting", "balanced_accuracy"): 0.585809,
        ("exact_uniform", "brier"): 0.241698,
        ("calibrated_lr", "brier"): 0.242063,
    }
    for (method_id, metric), expected in rounded_expectations.items():
        actual = float(canonical.loc[canonical["method_id"] == method_id, metric].mean())
        if round(actual, 6) != expected:
            raise CorruptCheckpointError(
                f"CORRUPT_CHECKPOINT: yayımlanmış özet değeri uyuşmazlığı: {method_id}/{metric}"
            )
    return {
        "path": path.as_posix(), "sha256": file_sha256(path),
        "mean_count_checked": checked, "all_means_equal": True,
    }


def build_canonical_source(config: dict[str, Any]) -> tuple[pd.DataFrame, bytes, dict[str, Any]]:
    settings = config["soft_voting_bootstrap"]
    completion_path = Path(settings["full_soft_voting_complete"])
    completion_hash = file_sha256(completion_path)
    if completion_hash != settings["full_soft_voting_complete_sha256"]:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full soft-voting completion hash")
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if (
        completion.get("completion_status") != "COMPLETE"
        or completion.get("full_soft_voting_run_signature")
        != settings["full_soft_voting_run_signature"]
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full soft-voting completion marker")
    marker_map = completion.get("fold_marker_sha256", {})
    if (
        len(marker_map) != FOLD_COUNT
        or _canonical_json_hash(marker_map) != settings["fold_marker_map_sha256"]
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: fold marker map")

    checkpoint_root = Path(settings["full_soft_voting_checkpoint_root"])
    rows: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    for fold in range(FOLD_COUNT):
        name = f"fold_{fold:03d}"
        fold_rows, metrics_hash = _read_fold_metrics(
            checkpoint_root, fold, str(marker_map[name]),
            str(settings["full_soft_voting_run_signature"]),
        )
        rows.extend(fold_rows)
        source_hashes[(checkpoint_root / name / "ensemble_metrics.json").as_posix()] = metrics_hash
    canonical = pd.DataFrame(rows, columns=CANONICAL_COLUMNS)
    order = {name: index for index, name in enumerate(METHOD_ORDER)}
    canonical["_method_order"] = canonical["method_id"].map(order)
    canonical = canonical.sort_values(
        ["outer_fold", "_method_order"], kind="mergesort"
    ).drop(columns="_method_order").reset_index(drop=True)
    participant_counts = canonical.groupby("participant_key", sort=True)["method_id"].nunique()
    experiment_counts = canonical.drop_duplicates("participant_key")["experiment"].value_counts()
    if (
        len(canonical) != EXPECTED_CANONICAL_ROWS
        or canonical["outer_fold"].nunique() != FOLD_COUNT
        or canonical["participant_key"].nunique() != FOLD_COUNT
        or canonical.duplicated(["participant_key", "method_id"]).any()
        or not (participant_counts == len(METHOD_ORDER)).all()
        or experiment_counts.to_dict() != {2: 30, 3: 28}
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: canonical kaynak kapsamı")
    selected_crosscheck = _crosscheck_selected(canonical, settings)
    summary_crosscheck = _crosscheck_summary(canonical, settings)
    payload = _csv_bytes(canonical.to_dict("records"), CANONICAL_COLUMNS)
    provenance = {
        "source_mode": SOURCE_MODE,
        "source_json_count": FOLD_COUNT,
        "canonical_row_count": len(canonical),
        "participant_count": canonical["participant_key"].nunique(),
        "methods_per_fold": len(METHOD_ORDER),
        "full_soft_voting_completion_sha256": completion_hash,
        "fold_marker_map_sha256": _canonical_json_hash(marker_map),
        "ensemble_metrics_sha256": source_hashes,
        "canonical_source_sha256": hashlib.sha256(payload).hexdigest(),
        "selected_metrics_crosscheck": selected_crosscheck,
        "summary_crosscheck": summary_crosscheck,
    }
    return canonical, payload, provenance


def bootstrap_run_signature(settings: dict[str, Any], provenance: dict[str, Any]) -> str:
    payload = {
        "protocol_version": PROTOCOL,
        "analysis_schema_version": settings["analysis_schema_version"],
        "full_soft_voting_run_signature": settings["full_soft_voting_run_signature"],
        "full_soft_voting_completion_sha256": provenance["full_soft_voting_completion_sha256"],
        "fold_marker_map_sha256": provenance["fold_marker_map_sha256"],
        "ensemble_metrics_sha256": provenance["ensemble_metrics_sha256"],
        "canonical_source_sha256": provenance["canonical_source_sha256"],
        "bootstrap_config_sha256": bootstrap_config_sha256(settings),
    }
    return _canonical_json_hash(payload)


def _bootstrap_means(
    deltas: np.ndarray,
    experiments: np.ndarray,
    *,
    scope: str,
    resamples: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    deltas = np.asarray(deltas, dtype=float)
    experiments = np.asarray(experiments, dtype=int)
    if scope == "overall":
        parts = []
        for experiment in (2, 3):
            values = deltas[experiments == experiment]
            indices = rng.integers(0, len(values), size=(resamples, len(values)))
            parts.append(values[indices].sum(axis=1))
        return (parts[0] + parts[1]) / len(deltas)
    experiment = int(scope.removeprefix("experiment_"))
    values = deltas[experiments == experiment]
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    return values[indices].mean(axis=1)


def _percentile_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return float(lower), float(upper)


def _decision(lower: float, upper: float) -> str:
    if lower > 0:
        return "candidate_supported"
    if upper < 0:
        return "reference_supported"
    return "inconclusive"


def compute_bootstrap_results(
    canonical: pd.DataFrame, settings: dict[str, Any]
) -> pd.DataFrame:
    resamples = int(settings["bootstrap_resamples"])
    confidence = float(settings["confidence_level"])
    seed = int(settings["seed"])
    tie_tolerance = float(settings["tie_tolerance"])
    rows: list[dict[str, Any]] = []
    for comparison_id, candidate, reference in COMPARISONS:
        candidate_rows = canonical.loc[canonical["method_id"] == candidate].set_index("participant_key")
        reference_rows = canonical.loc[canonical["method_id"] == reference].set_index("participant_key")
        if not candidate_rows.index.equals(reference_rows.index):
            raise RuntimeError(f"Eşli participant anahtarları uyuşmuyor: {comparison_id}")
        experiments = candidate_rows["experiment"].to_numpy(int)
        for scope in SCOPES:
            mask = np.ones(len(candidate_rows), dtype=bool)
            if scope != "overall":
                mask = experiments == int(scope.removeprefix("experiment_"))
            for metric, direction in METRIC_DIRECTIONS.items():
                candidate_values = candidate_rows[metric].to_numpy(float)
                reference_values = reference_rows[metric].to_numpy(float)
                raw = candidate_values - reference_values
                boot = _bootstrap_means(
                    raw, experiments, scope=scope, resamples=resamples, seed=seed
                )
                raw_lower, raw_upper = _percentile_interval(boot, confidence)
                sign = -1.0 if direction == "lower_is_better" else 1.0
                oriented = sign * raw[mask]
                oriented_lower, oriented_upper = sorted((sign * raw_lower, sign * raw_upper))
                candidate_better = int(np.sum(oriented > tie_tolerance))
                ties = int(np.sum(np.abs(oriented) <= tie_tolerance))
                reference_better = int(np.sum(oriented < -tie_tolerance))
                primary = (
                    comparison_id == "selected_soft_voting_vs_calibrated_lr"
                    and scope == "overall" and metric == "brier"
                )
                rows.append({
                    "comparison_id": comparison_id,
                    "candidate": candidate,
                    "reference": reference,
                    "scope": scope,
                    "metric": metric,
                    "metric_direction": direction,
                    "analysis_role": "primary" if primary else "exploratory_secondary",
                    "participant_count": int(mask.sum()),
                    "candidate_mean": float(candidate_values[mask].mean()),
                    "reference_mean": float(reference_values[mask].mean()),
                    "raw_delta_mean": float(raw[mask].mean()),
                    "raw_delta_median": float(np.median(raw[mask])),
                    "raw_delta_ci_lower": raw_lower,
                    "raw_delta_ci_upper": raw_upper,
                    "oriented_improvement": float(oriented.mean()),
                    "oriented_ci_lower": oriented_lower,
                    "oriented_ci_upper": oriented_upper,
                    "candidate_better_count": candidate_better,
                    "tie_count": ties,
                    "reference_better_count": reference_better,
                    "candidate_better_fraction": candidate_better / int(mask.sum()),
                    "bootstrap_resamples": resamples,
                    "confidence_level": confidence,
                    "seed": seed,
                    "ci_method": str(settings["ci_method"]),
                    "decision_label": _decision(oriented_lower, oriented_upper),
                })
    result = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    if len(result) != EXPECTED_RESULT_ROWS:
        raise RuntimeError("Bootstrap sonuç satır sayısı 180 değil.")
    return result


def compute_primary_heterogeneity(
    canonical: pd.DataFrame, settings: dict[str, Any]
) -> pd.DataFrame:
    candidate = canonical.loc[
        canonical["method_id"] == "selected_soft_voting"
    ].set_index("participant_key")
    reference = canonical.loc[canonical["method_id"] == "calibrated_lr"].set_index("participant_key")
    raw = candidate["brier"].to_numpy(float) - reference["brier"].to_numpy(float)
    experiments = candidate["experiment"].to_numpy(int)
    exp2 = raw[experiments == 2]
    exp3 = raw[experiments == 3]
    rng = np.random.Generator(np.random.PCG64(int(settings["seed"])))
    count = int(settings["bootstrap_resamples"])
    draw2 = exp2[rng.integers(0, len(exp2), size=(count, len(exp2)))].mean(axis=1)
    draw3 = exp3[rng.integers(0, len(exp3), size=(count, len(exp3)))].mean(axis=1)
    distribution = draw3 - draw2
    lower, upper = _percentile_interval(distribution, float(settings["confidence_level"]))
    row = {
        "comparison_id": "selected_soft_voting_vs_calibrated_lr",
        "metric": "brier",
        "experiment_2_participant_count": len(exp2),
        "experiment_3_participant_count": len(exp3),
        "experiment_2_raw_delta_mean": float(exp2.mean()),
        "experiment_3_raw_delta_mean": float(exp3.mean()),
        "experiment_3_minus_experiment_2": float(exp3.mean() - exp2.mean()),
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_resamples": count,
        "confidence_level": float(settings["confidence_level"]),
        "seed": int(settings["seed"]),
        "ci_method": str(settings["ci_method"]),
        "decision_label": "supported_difference" if lower > 0 or upper < 0 else "inconclusive",
    }
    return pd.DataFrame([row], columns=HETEROGENEITY_COLUMNS)


def _primary_statement(primary: pd.Series) -> str:
    lower = float(primary["raw_delta_ci_lower"])
    upper = float(primary["raw_delta_ci_upper"])
    if lower <= 0 <= upper:
        return "Selected soft voting’in calibrated LR’ye karşı güvenilir Brier üstünlüğü gösterilmedi."
    if upper < 0:
        return "Selected soft voting için calibrated LR'den daha düşük Brier desteklendi."
    return "Calibrated LR için selected soft voting'den daha düşük Brier desteklendi."


def _save_figure_atomic(results: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    brier = results.loc[results["metric"] == "brier"].reset_index(drop=True)
    labels = [f"{row.comparison_id}\n{row.scope}" for row in brier.itertuples()]
    values = brier["oriented_improvement"].to_numpy(float)
    lower = values - brier["oriented_ci_lower"].to_numpy(float)
    upper = brier["oriented_ci_upper"].to_numpy(float) - values
    y = np.arange(len(brier))
    figure, axis = plt.subplots(figsize=(11, 10))
    axis.errorbar(values, y, xerr=np.vstack([lower, upper]), fmt="o", capsize=3)
    axis.axvline(0.0, color="black", linewidth=1)
    axis.set_yticks(y, labels)
    axis.set_xlabel("Oriented Brier improvement (positive favors candidate)")
    axis.set_title("Participant-paired soft-voting bootstrap, 95% percentile CI")
    axis.invert_yaxis()
    figure.tight_layout()
    temporary = Path(str(output) + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(temporary, format="png", dpi=150, metadata={"Software": "bbbd_eeg"})
        plt.close(figure)
        with temporary.open("ab") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except BaseException:
        plt.close(figure)
        if temporary.exists():
            temporary.unlink()
        raise


def cleanup_markerless_outputs() -> list[str]:
    paths = _paths()
    if paths["complete"].exists():
        return []
    removed: list[str] = []
    for name, path in paths.items():
        if name == "complete":
            continue
        for candidate in (path, Path(str(path) + ".partial"), Path(str(path) + ".finalizing")):
            if candidate.is_file():
                candidate.unlink()
                removed.append(candidate.as_posix())
    return removed


def verify_bootstrap_complete(
    config: dict[str, Any],
    canonical: pd.DataFrame | None = None,
    source_payload: bytes | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    settings = config["soft_voting_bootstrap"]
    paths = _paths()
    if not paths["complete"].is_file():
        return None
    if canonical is None or source_payload is None or provenance is None:
        canonical, source_payload, provenance = build_canonical_source(config)
    marker = json.loads(paths["complete"].read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: bootstrap completion status")
    expected_signature = bootstrap_run_signature(settings, provenance)
    if marker.get("run_signature") != expected_signature:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: bootstrap completion")
    if marker.get("source_provenance") != provenance:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: bootstrap source provenance")
    for name, path in paths.items():
        if name == "complete":
            continue
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: bootstrap output {name}")
    expected_counts = {"source": 290, "comparisons": 180, "heterogeneity": 1}
    actual_counts = {name: csv_row_count(paths[name]) for name in expected_counts}
    if marker.get("counts") != actual_counts or actual_counts != expected_counts:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: bootstrap output satır sayıları")
    if file_sha256(paths["source"]) != hashlib.sha256(source_payload).hexdigest():
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: canonical source output")
    return marker


def validate_bootstrap_plan(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["soft_voting_bootstrap"]
    canonical, payload, provenance = build_canonical_source(config)
    return {
        "status": "PLAN_VALID",
        "source_mode": SOURCE_MODE,
        "source_json_count": provenance["source_json_count"],
        "canonical_row_count": len(canonical),
        "participant_count": canonical["participant_key"].nunique(),
        "experiment_participant_counts": {"2": 30, "3": 28},
        "methods_per_fold": len(METHOD_ORDER),
        "selected_csv_crosscheck_rows": provenance["selected_metrics_crosscheck"]["row_count"],
        "bootstrap_result_row_count": EXPECTED_RESULT_ROWS,
        "bootstrap_resamples": settings["bootstrap_resamples"],
        "canonical_source_sha256": hashlib.sha256(payload).hexdigest(),
        "run_signature": bootstrap_run_signature(settings, provenance),
        "model_fit_count": 0,
        "calibrator_fit_count": 0,
        "ensemble_fit_count": 0,
        "writes_or_recomputations_performed": 0,
    }


def run_bootstrap_analysis(config: dict[str, Any], *, confirmed: bool) -> dict[str, Any]:
    if not confirmed:
        raise ValueError("Bootstrap analizi açık --confirm-analysis onayı gerektirir.")
    settings = config["soft_voting_bootstrap"]
    canonical, source_payload, provenance = build_canonical_source(config)
    existing = verify_bootstrap_complete(config, canonical, source_payload, provenance)
    if existing is not None:
        return {
            "status": "VERIFIED_COMPLETE", "recomputation_count": 0,
            "model_fit_count": 0, "calibrator_fit_count": 0, "ensemble_fit_count": 0,
            "run_signature": existing["run_signature"],
            "primary_result": existing["primary_result"],
        }
    cleanup_markerless_outputs()
    source_before = dict(provenance)
    results = compute_bootstrap_results(canonical, settings)
    heterogeneity = compute_primary_heterogeneity(canonical, settings)
    primary = results.loc[results["analysis_role"] == "primary"]
    if len(primary) != 1:
        raise RuntimeError("Tam bir ana bootstrap sonucu bekleniyordu.")
    primary_row = primary.iloc[0]
    paths = _paths()
    atomic_bytes(paths["source"], source_payload)
    atomic_bytes(paths["comparisons"], _csv_bytes(results.to_dict("records"), RESULT_COLUMNS))
    atomic_bytes(
        paths["heterogeneity"],
        _csv_bytes(heterogeneity.to_dict("records"), HETEROGENEITY_COLUMNS),
    )
    _save_figure_atomic(results, paths["forest"])
    secondary = results.loc[
        (results["scope"] == "overall")
        & (results["metric"] == "brier")
        & results["comparison_id"].isin([
            "exact_uniform_vs_calibrated_lr",
            "selected_soft_voting_vs_exact_uniform",
        ])
    ]
    summary = {
        "completion_status": "COMPLETE",
        "protocol_version": PROTOCOL,
        "analysis_schema_version": settings["analysis_schema_version"],
        "run_signature": bootstrap_run_signature(settings, provenance),
        "bootstrap_config_sha256": bootstrap_config_sha256(settings),
        "source_provenance": provenance,
        "participant_count": 58,
        "experiment_participant_counts": {"2": 30, "3": 28},
        "comparison_count": len(COMPARISONS),
        "scope_count": len(SCOPES),
        "metric_count": len(METRICS),
        "result_row_count": len(results),
        "bootstrap_resamples": settings["bootstrap_resamples"],
        "confidence_level": settings["confidence_level"],
        "seed": settings["seed"],
        "ci_method": settings["ci_method"],
        "multiplicity_correction": "none_primary_single_pre_specified_comparison",
        "primary_result": primary_row.to_dict(),
        "primary_interpretation_tr": _primary_statement(primary_row),
        "secondary_brier_results": secondary.to_dict("records"),
        "heterogeneity": heterogeneity.iloc[0].to_dict(),
        "model_fit_count": 0,
        "calibrator_fit_count": 0,
        "ensemble_fit_count": 0,
        "raw_bootstrap_distributions_saved": False,
    }
    atomic_json(paths["summary"], summary)
    _, source_after, provenance_after = build_canonical_source(config)
    if source_before != provenance_after or source_payload != source_after:
        raise RuntimeError("Full soft-voting kaynakları analiz sırasında değişti.")
    marker = {
        "completion_status": "COMPLETE",
        "protocol_version": PROTOCOL,
        "analysis_schema_version": settings["analysis_schema_version"],
        "run_signature": bootstrap_run_signature(settings, provenance),
        "bootstrap_config_sha256": bootstrap_config_sha256(settings),
        "source_provenance": provenance,
        "counts": {"source": 290, "comparisons": 180, "heterogeneity": 1},
        "file_sha256": {
            name: file_sha256(path) for name, path in paths.items() if name != "complete"
        },
        "primary_result": primary_row.to_dict(),
        "model_fit_count": 0,
        "calibrator_fit_count": 0,
        "ensemble_fit_count": 0,
    }
    atomic_json(paths["complete"], marker)  # marker-last
    verify_bootstrap_complete(config, canonical, source_payload, provenance)
    return {
        "status": "COMPLETED", "recomputation_count": 1,
        "model_fit_count": 0, "calibrator_fit_count": 0, "ensemble_fit_count": 0,
        "run_signature": marker["run_signature"],
        "canonical_source_sha256": provenance["canonical_source_sha256"],
        "primary_result": primary_row.to_dict(),
        "primary_interpretation_tr": summary["primary_interpretation_tr"],
        "heterogeneity": heterogeneity.iloc[0].to_dict(),
    }
