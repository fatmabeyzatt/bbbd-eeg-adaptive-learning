"""Participant-paired bootstrap trade-off analysis for temporal methods."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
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


PROTOCOL = "paired_participant_temporal_bootstrap_v1"
ANALYSIS_SCHEMA_VERSION = 1
EXPECTED_PARTICIPANTS = 58
EXPECTED_SOURCE_ROWS = 174
EXPECTED_RESULT_ROWS = 63

SOURCE_METHOD_MAPPING = {
    "selected_temporal": "selected_temporal",
    "simple_persistence": "simple_persistence",
    "instantaneous_lr": "instantaneous_lr",
}
METHODS = tuple(SOURCE_METHOD_MAPPING.values())
COMPARISONS = (
    ("selected_temporal_vs_simple_persistence", "selected_temporal", "simple_persistence"),
    ("selected_temporal_vs_instantaneous_lr", "selected_temporal", "instantaneous_lr"),
    ("simple_persistence_vs_instantaneous_lr", "simple_persistence", "instantaneous_lr"),
)
SCOPES = ("overall", "experiment_2", "experiment_3")
METRIC_SOURCE_COLUMNS = {
    "recording_balanced_accuracy": "participant_macro_recording_balanced_accuracy",
    "attentive_false_alert_rate": "participant_macro_attentive_false_alert_rate",
    "distracted_miss_rate": "participant_macro_distracted_miss_rate",
    "distracted_detection_rate": "participant_macro_distracted_detection_rate",
    "median_first_alert_latency_seconds": "participant_macro_median_first_alert_latency_seconds",
    "attentive_alert_burden": "participant_macro_attentive_alert_burden",
    "distracted_alert_burden": "participant_macro_distracted_alert_burden",
}
METRIC_DIRECTIONS = {
    "recording_balanced_accuracy": "higher_is_better",
    "attentive_false_alert_rate": "lower_is_better",
    "distracted_miss_rate": "lower_is_better",
    "distracted_detection_rate": "higher_is_better",
    "median_first_alert_latency_seconds": "lower_is_better",
    "attentive_alert_burden": "lower_is_better",
    "distracted_alert_burden": "descriptive",
}
METRICS = tuple(METRIC_DIRECTIONS)

RESULT_COLUMNS = (
    "comparison_id", "candidate", "reference", "scope", "metric",
    "metric_direction", "confirmatory_status", "participant_count",
    "experiment_2_count", "experiment_3_count", "excluded_participant_count",
    "candidate_mean", "reference_mean", "raw_delta_mean", "raw_delta_median",
    "raw_delta_ci_lower", "raw_delta_ci_upper", "oriented_improvement",
    "oriented_ci_lower", "oriented_ci_upper", "candidate_better_count",
    "tie_count", "reference_better_count", "candidate_better_fraction",
    "decision", "bootstrap_resamples", "confidence_level", "seed", "ci_method",
)
HETEROGENEITY_COLUMNS = (
    "comparison_id", "metric", "experiment_2_participant_count",
    "experiment_3_participant_count", "experiment_2_raw_delta_mean",
    "experiment_3_raw_delta_mean", "heterogeneity_delta",
    "ci_lower", "ci_upper", "decision", "bootstrap_resamples",
    "confidence_level", "seed", "ci_method",
)


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def temporal_bootstrap_config_sha256(settings: dict[str, Any]) -> str:
    """Hash only this analysis section so prior protocol hashes remain unchanged."""
    return _canonical_hash(settings)


def _paths() -> dict[str, Path]:
    return {
        "comparisons": Path("outputs/metrics/temporal_bootstrap_comparisons.csv"),
        "heterogeneity": Path("outputs/metrics/temporal_bootstrap_heterogeneity.csv"),
        "summary": Path("outputs/metrics/temporal_bootstrap_summary.json"),
        "forest": Path("outputs/figures/temporal_bootstrap_forest.png"),
        "complete": Path("outputs/checkpoints/temporal_bootstrap_complete.json"),
    }


def _csv_bytes(rows: Iterable[dict[str, Any]], columns: Iterable[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=list(columns), lineterminator="\n", extrasaction="raise"
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _file_snapshot(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Temporal bootstrap kaynağı bulunamadı: {source}")
    stat = source.stat()
    return {
        "name": source.name,
        "sha256": file_sha256(source),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _source_snapshots(settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        "participant_metrics": _file_snapshot(settings["participant_metrics"]),
        "full_temporal_summary": _file_snapshot(settings["full_temporal_summary"]),
        "full_temporal_complete": _file_snapshot(settings["full_temporal_complete"]),
        "recording_metrics": _file_snapshot(settings["recording_metrics"]),
    }


def _verify_source_hashes(settings: dict[str, Any], snapshots: dict[str, Any]) -> None:
    expected = {
        "participant_metrics": settings["participant_metrics_sha256"],
        "full_temporal_summary": settings["full_temporal_summary_sha256"],
        "full_temporal_complete": settings["full_temporal_complete_sha256"],
        "recording_metrics": settings["recording_metrics_sha256"],
    }
    mismatches = [name for name, value in expected.items() if snapshots[name]["sha256"] != value]
    if mismatches:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal bootstrap sources: " + ", ".join(mismatches))


def _crosscheck_summary(
    canonical: pd.DataFrame, summary: dict[str, Any], *, tolerance: float
) -> None:
    if summary.get("full_temporal_run_signature") != (
        "a9cde9e09015d757609c7b4588adeb2bbb2f1d4e8930a86a57de6676a7de6824"
    ):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full temporal summary")
    if summary.get("temporal_config_sha256") != (
        "7373b76db3c71acd642c037920bd3c7094611677fe89c659101dff59743808ca"
    ):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: temporal config")
    reported = summary.get("participant_macro", {})
    for method in METHODS:
        source = canonical.loc[canonical["method_id"] == method]
        if method not in reported:
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: summary yöntemi eksik: {method}")
        for metric, source_column in METRIC_SOURCE_COLUMNS.items():
            actual = float(source[metric].mean())
            expected = float(reported[method][source_column])
            if not np.isclose(actual, expected, rtol=0.0, atol=tolerance):
                raise CorruptCheckpointError(
                    f"CORRUPT_CHECKPOINT: summary çapraz kontrolü: {method}/{metric}"
                )


def build_canonical_source(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and strictly validate the immutable participant-level source."""
    settings = config["temporal_bootstrap"]
    snapshots = _source_snapshots(settings)
    _verify_source_hashes(settings, snapshots)
    completion = json.loads(Path(settings["full_temporal_complete"]).read_text(encoding="utf-8"))
    if completion.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal completion status")
    if completion.get("full_temporal_run_signature") != settings["full_temporal_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full temporal completion")

    source = pd.read_csv(settings["participant_metrics"])
    required = {
        "outer_fold", "participant_key", "experiment", "evaluation_variant",
        *METRIC_SOURCE_COLUMNS.values(),
    }
    missing = sorted(required.difference(source.columns))
    if missing:
        raise ValueError("Temporal participant metrics sütunları eksik: " + ", ".join(missing))
    unknown = sorted(set(source["evaluation_variant"]) - set(SOURCE_METHOD_MAPPING))
    if unknown:
        raise ValueError("Bilinmeyen temporal yöntem kimliği: " + ", ".join(unknown))
    source["method_id"] = source["evaluation_variant"].map(SOURCE_METHOD_MAPPING)
    canonical = source.rename(
        columns={value: key for key, value in METRIC_SOURCE_COLUMNS.items()}
    )[["outer_fold", "participant_key", "experiment", "method_id", *METRICS]].copy()
    canonical = canonical.sort_values(["participant_key", "method_id"], kind="mergesort").reset_index(drop=True)

    if len(canonical) != EXPECTED_SOURCE_ROWS:
        raise ValueError(f"Temporal participant satır sayısı 174 değil: {len(canonical)}")
    if canonical.duplicated(["participant_key", "method_id"]).any():
        raise ValueError("Duplicate participant/method satırı bulundu.")
    if canonical["participant_key"].nunique() != EXPECTED_PARTICIPANTS:
        raise ValueError("Temporal bootstrap tam 58 participant gerektirir.")
    method_sets = canonical.groupby("participant_key")["method_id"].agg(lambda x: set(x))
    if not method_sets.map(lambda value: value == set(METHODS)).all():
        raise ValueError("Her participant için üç temporal yöntem zorunludur.")
    experiment_counts = canonical.drop_duplicates("participant_key")["experiment"].value_counts().to_dict()
    if experiment_counts != {2: 30, 3: 28}:
        raise ValueError(f"Deney participant dağılımı 30/28 değil: {experiment_counts}")
    if canonical.groupby("participant_key")["experiment"].nunique().max() != 1:
        raise ValueError("Participant birden fazla deneyle eşleşiyor.")
    non_latency = [metric for metric in METRICS if metric != "median_first_alert_latency_seconds"]
    if not np.isfinite(canonical[non_latency].to_numpy(float)).all():
        raise ValueError("Latency dışı temporal metriklerde NaN/Inf bulundu.")
    latency = canonical["median_first_alert_latency_seconds"].to_numpy(float)
    if np.isinf(latency).any():
        raise ValueError("Temporal latency değerlerinde Inf bulundu.")

    summary = json.loads(Path(settings["full_temporal_summary"]).read_text(encoding="utf-8"))
    _crosscheck_summary(canonical, summary, tolerance=float(settings["validation_tolerance"]))
    provenance = {
        "full_temporal_run_signature": settings["full_temporal_run_signature"],
        "temporal_config_sha256": settings["temporal_config_sha256"],
        "source_snapshots": snapshots,
        "participant_count": EXPECTED_PARTICIPANTS,
        "experiment_participant_counts": {"2": 30, "3": 28},
        "source_row_count": EXPECTED_SOURCE_ROWS,
    }
    return canonical, provenance


def temporal_bootstrap_run_signature(
    settings: dict[str, Any], provenance: dict[str, Any]
) -> str:
    payload = {
        "protocol_version": PROTOCOL,
        "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
        "full_temporal_run_signature": settings["full_temporal_run_signature"],
        "participant_metrics_sha256": provenance["source_snapshots"]["participant_metrics"]["sha256"],
        "full_temporal_completion_sha256": provenance["source_snapshots"]["full_temporal_complete"]["sha256"],
        "temporal_bootstrap_config_sha256": temporal_bootstrap_config_sha256(settings),
        "metric_comparison_schema": {
            "comparisons": COMPARISONS,
            "scopes": SCOPES,
            "metric_directions": METRIC_DIRECTIONS,
        },
    }
    return _canonical_hash(payload)


def _bootstrap_mean_deltas(
    deltas: np.ndarray,
    experiments: np.ndarray,
    *,
    scope: str,
    resamples: int,
    seed: int,
) -> np.ndarray:
    """Draw paired participant deltas, stratified 30/28 for overall scope."""
    values = np.asarray(deltas, dtype=float)
    groups = np.asarray(experiments, dtype=int)
    rng = np.random.Generator(np.random.PCG64(seed))
    if not len(values):
        raise ValueError("Bootstrap için participant bulunamadı.")
    if scope == "overall":
        sums = np.zeros(resamples, dtype=float)
        total = 0
        for experiment in (2, 3):
            subset = values[groups == experiment]
            if not len(subset):
                raise ValueError(f"Overall bootstrap deney {experiment} participant içermiyor.")
            indices = rng.integers(0, len(subset), size=(resamples, len(subset)))
            sums += subset[indices].sum(axis=1)
            total += len(subset)
        return sums / total
    experiment = int(scope.removeprefix("experiment_"))
    subset = values[groups == experiment]
    if not len(subset):
        raise ValueError(f"Bootstrap scope boş: {scope}")
    indices = rng.integers(0, len(subset), size=(resamples, len(subset)))
    return subset[indices].mean(axis=1)


def _percentile_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return float(lower), float(upper)


def _decision(lower: float, upper: float) -> str:
    if lower > 0:
        return "SUPPORTED_CANDIDATE_BETTER"
    if upper < 0:
        return "SUPPORTED_REFERENCE_BETTER"
    return "INCONCLUSIVE"


def _paired_metric_frame(
    canonical: pd.DataFrame, candidate: str, reference: str, metric: str
) -> tuple[pd.DataFrame, list[str]]:
    metadata = canonical.drop_duplicates("participant_key").set_index("participant_key")[["experiment"]]
    candidate_values = canonical.loc[canonical["method_id"] == candidate].set_index("participant_key")[[metric]]
    reference_values = canonical.loc[canonical["method_id"] == reference].set_index("participant_key")[[metric]]
    if not candidate_values.index.equals(reference_values.index):
        raise RuntimeError("Temporal yöntem participant anahtarları eşleşmiyor.")
    paired = metadata.join(candidate_values.rename(columns={metric: "candidate"})).join(
        reference_values.rename(columns={metric: "reference"})
    )
    missing = paired.index[paired[["candidate", "reference"]].isna().any(axis=1)].tolist()
    if metric != "median_first_alert_latency_seconds" and missing:
        raise ValueError(f"Latency dışı metrikte eş eksikliği: {metric}")
    paired = paired.dropna(subset=["candidate", "reference"])
    if not np.isfinite(paired[["candidate", "reference"]].to_numpy(float)).all():
        raise ValueError(f"Metrikte NaN/Inf bulundu: {metric}")
    return paired, missing


def compute_bootstrap_results(
    canonical: pd.DataFrame, settings: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    resamples = int(settings["bootstrap_resamples"])
    confidence = float(settings["confidence_level"])
    seed = int(settings["seed"])
    tolerance = float(settings["tie_tolerance"])
    rows: list[dict[str, Any]] = []
    exclusions: dict[str, Any] = {}
    for comparison_id, candidate, reference in COMPARISONS:
        for scope in SCOPES:
            for metric, direction in METRIC_DIRECTIONS.items():
                paired, missing = _paired_metric_frame(canonical, candidate, reference, metric)
                if scope != "overall":
                    paired = paired.loc[paired["experiment"] == int(scope.removeprefix("experiment_"))]
                if paired.empty:
                    raise ValueError(f"Boş paired temporal kapsam: {comparison_id}/{scope}/{metric}")
                raw = paired["candidate"].to_numpy(float) - paired["reference"].to_numpy(float)
                experiments = paired["experiment"].to_numpy(int)
                boot = _bootstrap_mean_deltas(
                    raw, experiments, scope=scope, resamples=resamples, seed=seed
                )
                raw_lower, raw_upper = _percentile_interval(boot, confidence)
                primary = (
                    comparison_id == "selected_temporal_vs_simple_persistence"
                    and scope == "overall"
                    and metric == "recording_balanced_accuracy"
                )
                row: dict[str, Any] = {
                    "comparison_id": comparison_id,
                    "candidate": candidate,
                    "reference": reference,
                    "scope": scope,
                    "metric": metric,
                    "metric_direction": direction,
                    "confirmatory_status": "PRIMARY_CONFIRMATORY" if primary else "SECONDARY_EXPLORATORY",
                    "participant_count": int(len(paired)),
                    "experiment_2_count": int((paired["experiment"] == 2).sum()),
                    "experiment_3_count": int((paired["experiment"] == 3).sum()),
                    "excluded_participant_count": int(
                        EXPECTED_PARTICIPANTS - len(paired) if scope == "overall"
                        else ({2: 30, 3: 28}[int(scope.removeprefix("experiment_"))] - len(paired))
                    ),
                    "candidate_mean": float(paired["candidate"].mean()),
                    "reference_mean": float(paired["reference"].mean()),
                    "raw_delta_mean": float(raw.mean()),
                    "raw_delta_median": float(np.median(raw)),
                    "raw_delta_ci_lower": raw_lower,
                    "raw_delta_ci_upper": raw_upper,
                    "bootstrap_resamples": resamples,
                    "confidence_level": confidence,
                    "seed": seed,
                    "ci_method": str(settings["ci_method"]),
                }
                if direction == "descriptive":
                    row.update({
                        "oriented_improvement": None, "oriented_ci_lower": None,
                        "oriented_ci_upper": None, "candidate_better_count": None,
                        "tie_count": None, "reference_better_count": None,
                        "candidate_better_fraction": None, "decision": "DESCRIPTIVE_ONLY",
                    })
                else:
                    sign = 1.0 if direction == "higher_is_better" else -1.0
                    oriented = sign * raw
                    oriented_lower, oriented_upper = sorted((sign * raw_lower, sign * raw_upper))
                    better = int(np.sum(oriented > tolerance))
                    ties = int(np.sum(np.abs(oriented) <= tolerance))
                    worse = int(np.sum(oriented < -tolerance))
                    row.update({
                        "oriented_improvement": float(oriented.mean()),
                        "oriented_ci_lower": float(oriented_lower),
                        "oriented_ci_upper": float(oriented_upper),
                        "candidate_better_count": better,
                        "tie_count": ties,
                        "reference_better_count": worse,
                        "candidate_better_fraction": better / len(paired),
                        "decision": _decision(oriented_lower, oriented_upper),
                    })
                rows.append(row)
                if metric == "median_first_alert_latency_seconds" and scope == "overall":
                    exclusions[comparison_id] = {
                        "effective_participant_count": int(len(paired)),
                        "experiment_2_count": int((paired["experiment"] == 2).sum()),
                        "experiment_3_count": int((paired["experiment"] == 3).sum()),
                        "excluded_participant_ids": sorted(missing),
                        "reason": "candidate_or_reference_latency_undefined_no_imputation",
                    }
    result = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    if len(result) != EXPECTED_RESULT_ROWS:
        raise RuntimeError(f"Temporal bootstrap sonuç satırı 63 değil: {len(result)}")
    if (result["confirmatory_status"] == "PRIMARY_CONFIRMATORY").sum() != 1:
        raise RuntimeError("Tam bir primary temporal bootstrap satırı bekleniyordu.")
    return result, exclusions


def compute_primary_heterogeneity(
    canonical: pd.DataFrame, settings: dict[str, Any]
) -> pd.DataFrame:
    paired, _ = _paired_metric_frame(
        canonical, "selected_temporal", "simple_persistence", "recording_balanced_accuracy"
    )
    raw = paired["candidate"].to_numpy(float) - paired["reference"].to_numpy(float)
    experiments = paired["experiment"].to_numpy(int)
    exp2 = raw[experiments == 2]
    exp3 = raw[experiments == 3]
    rng = np.random.Generator(np.random.PCG64(int(settings["seed"])))
    count = int(settings["bootstrap_resamples"])
    draw2 = exp2[rng.integers(0, len(exp2), size=(count, len(exp2)))].mean(axis=1)
    draw3 = exp3[rng.integers(0, len(exp3), size=(count, len(exp3)))].mean(axis=1)
    distribution = draw3 - draw2
    lower, upper = _percentile_interval(distribution, float(settings["confidence_level"]))
    return pd.DataFrame([{
        "comparison_id": "selected_temporal_vs_simple_persistence",
        "metric": "recording_balanced_accuracy",
        "experiment_2_participant_count": int(len(exp2)),
        "experiment_3_participant_count": int(len(exp3)),
        "experiment_2_raw_delta_mean": float(exp2.mean()),
        "experiment_3_raw_delta_mean": float(exp3.mean()),
        "heterogeneity_delta": float(exp3.mean() - exp2.mean()),
        "ci_lower": lower,
        "ci_upper": upper,
        "decision": "SUPPORTED_DIFFERENCE" if lower > 0 or upper < 0 else "INCONCLUSIVE",
        "bootstrap_resamples": count,
        "confidence_level": float(settings["confidence_level"]),
        "seed": int(settings["seed"]),
        "ci_method": str(settings["ci_method"]),
    }], columns=HETEROGENEITY_COLUMNS)


def _result_record(results: pd.DataFrame, metric: str) -> dict[str, Any]:
    selected = results.loc[
        (results["comparison_id"] == "selected_temporal_vs_simple_persistence")
        & (results["scope"] == "overall") & (results["metric"] == metric)
    ]
    if len(selected) != 1:
        raise RuntimeError(f"Tek trade-off sonucu bekleniyordu: {metric}")
    return _json_safe_record(selected.iloc[0].to_dict())


def _json_safe_record(record: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in record.items():
        if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
            clean[key] = None
        elif key.endswith("_count") and isinstance(value, (float, np.floating)) and value.is_integer():
            clean[key] = int(value)
        elif isinstance(value, np.generic):
            clean[key] = value.item()
        else:
            clean[key] = value
    return clean


def _tradeoff_summary(results: pd.DataFrame) -> dict[str, Any]:
    metrics = {
        name: _result_record(results, name) for name in (
            "recording_balanced_accuracy", "attentive_false_alert_rate",
            "distracted_miss_rate", "median_first_alert_latency_seconds",
            "attentive_alert_burden", "distracted_alert_burden",
        )
    }
    false_alert = metrics["attentive_false_alert_rate"]
    miss = metrics["distracted_miss_rate"]
    supported = (
        float(false_alert["oriented_ci_lower"]) > 0
        and float(miss["oriented_ci_upper"]) < 0
    )
    return {
        "label": "SUPPORTED_CONSERVATIVE_TRADEOFF" if supported else "TRADEOFF_NOT_FULLY_SUPPORTED",
        "interpretation": (
            "Selected temporal has supported lower false alerts but supported higher distracted misses; this is not net superiority."
            if supported else
            "The prespecified false-alert/miss conservative trade-off was not jointly supported."
        ),
        "components": metrics,
        "net_superiority_claimed": False,
    }


def _save_figure_atomic(results: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = results.loc[
        (results["comparison_id"] == "selected_temporal_vs_simple_persistence")
        & (results["scope"] == "overall")
        & (results["metric_direction"] != "descriptive")
    ].reset_index(drop=True)
    values = subset["oriented_improvement"].to_numpy(float)
    lower = values - subset["oriented_ci_lower"].to_numpy(float)
    upper = subset["oriented_ci_upper"].to_numpy(float) - values
    y = np.arange(len(subset))
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.errorbar(values, y, xerr=np.vstack([lower, upper]), fmt="o", capsize=3)
    axis.axvline(0.0, color="black", linewidth=1)
    axis.set_yticks(y, subset["metric"].tolist())
    axis.set_xlabel("Oriented improvement (positive favors selected temporal)")
    axis.set_title("Participant-paired temporal trade-offs, 95% percentile CI")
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


def verify_temporal_bootstrap_complete(
    config: dict[str, Any],
    canonical: pd.DataFrame | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    settings = config["temporal_bootstrap"]
    paths = _paths()
    if not paths["complete"].is_file():
        return None
    if canonical is None or provenance is None:
        canonical, provenance = build_canonical_source(config)
    marker = json.loads(paths["complete"].read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal bootstrap completion status")
    signature = temporal_bootstrap_run_signature(settings, provenance)
    if marker.get("run_signature") != signature:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: temporal bootstrap completion")
    if marker.get("source_provenance") != provenance:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal bootstrap source provenance")
    for name, path in paths.items():
        if name == "complete":
            continue
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: temporal bootstrap output {name}")
    counts = {
        "comparisons": csv_row_count(paths["comparisons"]),
        "heterogeneity": csv_row_count(paths["heterogeneity"]),
    }
    if counts != {"comparisons": EXPECTED_RESULT_ROWS, "heterogeneity": 1} or marker.get("counts") != counts:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal bootstrap output satır sayıları")
    return marker


def validate_temporal_bootstrap_plan(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["temporal_bootstrap"]
    canonical, provenance = build_canonical_source(config)
    return {
        "status": "PLAN_VALID",
        "participant_count": int(canonical["participant_key"].nunique()),
        "experiment_participant_counts": {"2": 30, "3": 28},
        "method_count": len(METHODS),
        "comparison_count": len(COMPARISONS),
        "scope_count": len(SCOPES),
        "metric_count": len(METRICS),
        "expected_result_row_count": EXPECTED_RESULT_ROWS,
        "bootstrap_resamples": int(settings["bootstrap_resamples"]),
        "seed": int(settings["seed"]),
        "temporal_bootstrap_config_sha256": temporal_bootstrap_config_sha256(settings),
        "run_signature": temporal_bootstrap_run_signature(settings, provenance),
        "model_fit_count": 0,
        "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
        "source_write_count": 0,
        "output_write_count": 0,
    }


def run_temporal_bootstrap(config: dict[str, Any], *, confirmed: bool) -> dict[str, Any]:
    if not confirmed:
        raise ValueError("Temporal bootstrap analizi açık --confirm-analysis onayı gerektirir.")
    settings = config["temporal_bootstrap"]
    canonical, provenance = build_canonical_source(config)
    existing = verify_temporal_bootstrap_complete(config, canonical, provenance)
    if existing is not None:
        return {
            "status": "VERIFIED_COMPLETE", "recomputation_count": 0,
            "model_fit_count": 0, "calibrator_fit_count": 0,
            "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
            "source_hash_mtime_change_count": 0,
            "run_signature": existing["run_signature"],
            "primary_result": existing["primary_result"],
            "tradeoff_label": existing["tradeoff_label"],
        }
    removed = cleanup_markerless_outputs()
    source_before = provenance["source_snapshots"]
    results, exclusions = compute_bootstrap_results(canonical, settings)
    heterogeneity = compute_primary_heterogeneity(canonical, settings)
    primary = results.loc[results["confirmatory_status"] == "PRIMARY_CONFIRMATORY"]
    if len(primary) != 1:
        raise RuntimeError("Tam bir primary temporal bootstrap sonucu bekleniyordu.")
    primary_record = _json_safe_record(primary.iloc[0].to_dict())
    tradeoff = _tradeoff_summary(results)
    latency_defined = {
        method: {
            "defined": int(canonical.loc[canonical["method_id"] == method, "median_first_alert_latency_seconds"].notna().sum()),
            "undefined": int(canonical.loc[canonical["method_id"] == method, "median_first_alert_latency_seconds"].isna().sum()),
        }
        for method in METHODS
    }
    paths = _paths()
    atomic_bytes(
        paths["comparisons"],
        _csv_bytes(
            (_json_safe_record(row) for row in results.to_dict("records")),
            RESULT_COLUMNS,
        ),
    )
    atomic_bytes(
        paths["heterogeneity"],
        _csv_bytes(
            (_json_safe_record(row) for row in heterogeneity.to_dict("records")),
            HETEROGENEITY_COLUMNS,
        ),
    )
    _save_figure_atomic(results, paths["forest"])
    secondary = results.loc[results["confirmatory_status"] == "SECONDARY_EXPLORATORY"]
    summary = {
        "completion_status": "COMPLETE",
        "protocol_version": PROTOCOL,
        "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
        "run_signature": temporal_bootstrap_run_signature(settings, provenance),
        "temporal_bootstrap_config_sha256": temporal_bootstrap_config_sha256(settings),
        "source_provenance": provenance,
        "participant_count": EXPECTED_PARTICIPANTS,
        "experiment_participant_counts": {"2": 30, "3": 28},
        "source_row_count": EXPECTED_SOURCE_ROWS,
        "result_row_count": EXPECTED_RESULT_ROWS,
        "primary_result": primary_record,
        "tradeoff": tradeoff,
        "latency_defined_counts_by_method": latency_defined,
        "latency_pairwise_exclusions": exclusions,
        "latency_status": "SECONDARY_EXPLORATORY_PAIRWISE_DEFINED_NO_IMPUTATION",
        "heterogeneity": _json_safe_record(heterogeneity.iloc[0].to_dict()),
        "secondary_decision_distribution": {
            str(key): int(value) for key, value in secondary["decision"].value_counts().sort_index().items()
        },
        "bootstrap_resamples": int(settings["bootstrap_resamples"]),
        "confidence_level": float(settings["confidence_level"]),
        "seed": int(settings["seed"]),
        "ci_method": str(settings["ci_method"]),
        "raw_bootstrap_distributions_saved": False,
        "model_fit_count": 0, "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
        "removed_stale_temporal_bootstrap_outputs": removed,
    }
    atomic_json(paths["summary"], summary)
    _, provenance_after = build_canonical_source(config)
    if source_before != provenance_after["source_snapshots"]:
        raise RuntimeError("Full temporal kaynak hash/mtime değerleri analiz sırasında değişti.")
    marker = {
        "completion_status": "COMPLETE",
        "protocol_version": PROTOCOL,
        "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
        "run_signature": temporal_bootstrap_run_signature(settings, provenance),
        "temporal_bootstrap_config_sha256": temporal_bootstrap_config_sha256(settings),
        "source_provenance": provenance,
        "counts": {"comparisons": EXPECTED_RESULT_ROWS, "heterogeneity": 1},
        "file_sha256": {name: file_sha256(path) for name, path in paths.items() if name != "complete"},
        "primary_result": primary_record,
        "tradeoff_label": tradeoff["label"],
        "model_fit_count": 0, "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
    }
    atomic_json(paths["complete"], marker)  # marker-last
    verify_temporal_bootstrap_complete(config, canonical, provenance)
    return {
        "status": "COMPLETED", "recomputation_count": 1,
        "model_fit_count": 0, "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
        "source_hash_mtime_change_count": 0,
        "run_signature": marker["run_signature"],
        "temporal_bootstrap_config_sha256": marker["temporal_bootstrap_config_sha256"],
        "primary_result": primary_record,
        "tradeoff_label": tradeoff["label"],
        "heterogeneity": summary["heterogeneity"],
        "output_sha256": marker["file_sha256"],
    }
