"""Katılımcı-temelli, eşlenmiş ve keşifsel EEG özellik analizi yardımcıları."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names


CONDITIONS = ("attentive", "distracted_dual_task")
RECORDING_KEYS = (
    "experiment", "participant_key", "subject_id", "session", "condition", "task",
    "recording_key",
)
PAIR_KEYS = ("experiment", "participant_key", "task")
PARTICIPANT_KEYS = ("experiment", "participant_key", "subject_id")
DIFFERENCE_DIRECTION = "distracted_dual_task - attentive"


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_feature_table(
    frame: pd.DataFrame,
    *,
    expected_rows: int | None = None,
    expected_participants: int | None = None,
) -> dict[str, Any]:
    """Gerçek CSV şemasını ve 65 sayısal özelliği sessiz varsayım yapmadan doğrular."""
    features = feature_names()
    expected_columns = list(BENCHMARK_METADATA_COLUMNS) + features
    if list(frame.columns) != expected_columns:
        missing = sorted(set(expected_columns) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(expected_columns))
        raise ValueError(f"Özellik CSV şeması geçersiz: missing={missing}, extra={extra}")
    if len(features) != 65 or len(set(features)) != 65:
        raise ValueError("Doğrulanmış özellik şeması 65 benzersiz sütun içermelidir.")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Beklenmeyen pencere satırı: {len(frame)}")
    if frame["window_id"].duplicated().any():
        raise ValueError("Özellik CSV duplicate window_id içeriyor.")
    if set(frame["condition"].astype(str)) != set(CONDITIONS):
        raise ValueError("Beklenen attentive/distracted koşulları bulunamadı.")
    if expected_participants is not None and frame["participant_key"].nunique() != expected_participants:
        raise ValueError("Beklenmeyen participant_key sayısı.")
    nonnumeric = [name for name in features if not pd.api.types.is_numeric_dtype(frame[name])]
    if nonnumeric:
        raise TypeError("Sayısal olmayan EEG özellikleri: " + ", ".join(nonnumeric))
    values = frame[features].to_numpy(dtype=float, copy=False)
    nonfinite = int(values.size - np.isfinite(values).sum())
    if nonfinite:
        raise ValueError(f"Özellik tablosunda {nonfinite} NaN/Inf değer var.")
    variances = frame[features].var(ddof=0)
    return {
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "metadata_count": len(BENCHMARK_METADATA_COLUMNS),
        "feature_count": len(features),
        "participant_count": int(frame["participant_key"].nunique()),
        "duplicate_window_count": int(frame["window_id"].duplicated().sum()),
        "nonfinite_feature_count": nonfinite,
        "constant_features": sorted(variances[variances == 0].index.tolist()),
        "feature_dtypes": {name: str(frame[name].dtype) for name in features},
    }


def aggregate_recordings(
    windows: pd.DataFrame, features: list[str] | None = None
) -> pd.DataFrame:
    """Örtüşen pencereleri önce kayıt içinde ortalar; her kayıt tek satır olur."""
    schema = features or feature_names()
    missing = [column for column in (*RECORDING_KEYS, *schema) if column not in windows]
    if missing:
        raise ValueError("Kayıt toplulaştırması için eksik sütunlar: " + ", ".join(missing))
    grouped = windows.groupby(list(RECORDING_KEYS), sort=True, dropna=False)
    result = grouped[schema].mean().reset_index()
    counts = grouped.size().rename("window_count").reset_index()
    result = counts.merge(result, on=list(RECORDING_KEYS), validate="one_to_one")
    if result["recording_key"].duplicated().any():
        raise ValueError("recording_key birden fazla kayıt özetine dönüştü.")
    return result.sort_values(list(RECORDING_KEYS), kind="mergesort").reset_index(drop=True)


def pair_task_recordings(
    recordings: pd.DataFrame, features: list[str] | None = None
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Aynı deney+participant+task içindeki iki koşul kaydını açıkça eşler."""
    schema = features or feature_names()
    rows: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    for key, group in recordings.groupby(list(PAIR_KEYS), sort=True, dropna=False):
        condition_counts = Counter(group["condition"].astype(str))
        subjects = group["subject_id"].astype(str).unique().tolist()
        if len(subjects) != 1:
            raise ValueError("Bir participant eşleme grubunda birden fazla subject_id bulundu.")
        subject_id = subjects[0]
        pair_key = f"experiment-{key[0]}|participant-{key[1]}|task-{key[2]}"
        if any(condition_counts[name] > 1 for name in CONDITIONS):
            raise ValueError(f"Eşleme grubunda duplicate koşul kaydı: {pair_key}")
        missing = [name for name in CONDITIONS if condition_counts[name] == 0]
        if missing:
            unmatched.append({
                "pair_key": pair_key,
                "experiment": int(key[0]),
                "participant_key": str(key[1]),
                "subject_id": subject_id,
                "task": str(key[2]),
                "missing_conditions": missing,
                "present_conditions": sorted(condition_counts),
            })
            continue
        attentive = group.loc[group["condition"] == CONDITIONS[0]].iloc[0]
        distracted = group.loc[group["condition"] == CONDITIONS[1]].iloc[0]
        row: dict[str, Any] = {
            "pair_key": pair_key,
            **dict(zip(PAIR_KEYS, key, strict=True)),
            "subject_id": subject_id,
            "attentive_recording_key": attentive["recording_key"],
            "distracted_recording_key": distracted["recording_key"],
            "attentive_window_count": int(attentive["window_count"]),
            "distracted_window_count": int(distracted["window_count"]),
        }
        for name in schema:
            a = float(attentive[name])
            d = float(distracted[name])
            row[f"attentive_{name}"] = a
            row[f"distracted_{name}"] = d
            row[f"difference_{name}"] = d - a
        rows.append(row)
    paired = pd.DataFrame(rows)
    if not paired.empty:
        paired = paired.sort_values(list(PAIR_KEYS), kind="mergesort").reset_index(drop=True)
    return paired, unmatched


def aggregate_participants(
    paired_tasks: pd.DataFrame, features: list[str] | None = None
) -> pd.DataFrame:
    """Her participant_key için görev eşlerinin koşul ortalaması ve tek farkını üretir."""
    schema = features or feature_names()
    value_columns = [
        f"{prefix}_{name}"
        for prefix in ("attentive", "distracted", "difference")
        for name in schema
    ]
    missing = [column for column in (*PARTICIPANT_KEYS, *value_columns) if column not in paired_tasks]
    if missing:
        raise ValueError("Katılımcı toplulaştırması için eksik sütunlar: " + ", ".join(missing))
    grouped = paired_tasks.groupby(list(PARTICIPANT_KEYS), sort=True, dropna=False)
    result = grouped[value_columns].mean().reset_index()
    pair_counts = grouped.size().rename("paired_task_count").reset_index()
    result = pair_counts.merge(result, on=list(PARTICIPANT_KEYS), validate="one_to_one")
    if result["participant_key"].duplicated().any():
        raise ValueError("participant_key farklı deneyler arasında karıştı veya duplicate oluştu.")
    return result.sort_values(list(PARTICIPANT_KEYS), kind="mergesort").reset_index(drop=True)


def paired_cohens_dz(differences: Iterable[float]) -> float:
    values = np.asarray(list(differences), dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Cohen dz için sonlu, boş olmayan fark vektörü gerekir.")
    if np.all(values == 0):
        return 0.0
    standard_deviation = float(np.std(values, ddof=1))
    if standard_deviation == 0:
        raise ValueError("Sıfır varyanslı fakat sıfır olmayan fark için Cohen dz tanımsızdır.")
    return float(np.mean(values) / standard_deviation)


def matched_pairs_rank_biserial(differences: Iterable[float]) -> float:
    values = np.asarray(list(differences), dtype=float)
    nonzero = values[values != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    denominator = float(ranks.sum())
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / denominator)


def wilcoxon_two_sided(
    differences: Iterable[float], zero_method: str = "wilcox"
) -> tuple[float, float, list[str]]:
    """Sıfır farkları wilcox politikasıyla dışlar; tümü sıfırsa p=1 üretir."""
    values = np.asarray(list(differences), dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Wilcoxon için sonlu, boş olmayan fark vektörü gerekir.")
    if np.all(values == 0):
        return 0.0, 1.0, ["all_differences_zero"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = wilcoxon(
            values,
            alternative="two-sided",
            zero_method=zero_method,
            method="auto",
        )
    messages = [str(item.message) for item in caught]
    if not np.isfinite(result.statistic) or not np.isfinite(result.pvalue):
        raise ValueError("Wilcoxon sonlu istatistik ve p-değeri üretmedi.")
    return float(result.statistic), float(result.pvalue), messages


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("BH-FDR için sonlu p-değerleri gerekir.")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-değerleri [0, 1] aralığında olmalıdır.")
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    adjusted = ranked * values.size / np.arange(1, values.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def bootstrap_mean_confidence_intervals(
    differences: np.ndarray,
    *,
    iterations: int,
    seed: int,
    confidence_level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Katılımcıları bütün özellikleriyle birlikte yeniden örnekler."""
    matrix = np.asarray(differences, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise ValueError("Bootstrap girdisi participants × features biçiminde sonlu olmalıdır.")
    if iterations < 2000:
        raise ValueError("Participant bootstrap en az 2.000 tekrar kullanmalıdır.")
    if not 0 < confidence_level < 1:
        raise ValueError("Bootstrap güven düzeyi (0, 1) aralığında olmalıdır.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, matrix.shape[0], size=(iterations, matrix.shape[0]))
    bootstrap_means = matrix[indices].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    return (
        np.quantile(bootstrap_means, alpha, axis=0),
        np.quantile(bootstrap_means, 1.0 - alpha, axis=0),
    )


def _effect_direction(mean_difference: float) -> str:
    if mean_difference > 0:
        return "higher_in_distracted_dual_task"
    if mean_difference < 0:
        return "lower_in_distracted_dual_task"
    return "no_mean_difference"


def _single_feature_statistics(
    attentive: np.ndarray,
    distracted: np.ndarray,
    differences: np.ndarray,
    *,
    zero_method: str,
) -> dict[str, Any]:
    statistic, p_value, warning_messages = wilcoxon_two_sided(differences, zero_method)
    q25, q75 = np.quantile(differences, [0.25, 0.75])
    mean_difference = float(np.mean(differences))
    return {
        "attentive_participant_mean": float(np.mean(attentive)),
        "distracted_dual_task_participant_mean": float(np.mean(distracted)),
        "mean_difference": mean_difference,
        "median_difference": float(np.median(differences)),
        "std_difference": float(np.std(differences, ddof=1)),
        "iqr_difference": float(q75 - q25),
        "positive_difference_count": int(np.sum(differences > 0)),
        "negative_difference_count": int(np.sum(differences < 0)),
        "zero_difference_count": int(np.sum(differences == 0)),
        "cohens_dz": paired_cohens_dz(differences),
        "rank_biserial_correlation": matched_pairs_rank_biserial(differences),
        "wilcoxon_statistic": statistic,
        "wilcoxon_p_value": p_value,
        "wilcoxon_warnings": " | ".join(warning_messages) or "none",
        "effect_direction": _effect_direction(mean_difference),
        "n_participants": int(differences.size),
    }


def compute_paired_feature_statistics(
    participants: pd.DataFrame,
    settings: dict[str, Any],
    features: list[str] | None = None,
) -> pd.DataFrame:
    schema = features or feature_names()
    differences = participants[[f"difference_{name}" for name in schema]].to_numpy(float)
    ci_low, ci_high = bootstrap_mean_confidence_intervals(
        differences,
        iterations=int(settings["bootstrap_iterations"]),
        seed=int(settings["bootstrap_seed"]),
        confidence_level=float(settings["confidence_level"]),
    )
    rows = []
    for index, name in enumerate(schema):
        row = {"feature": name}
        row.update(_single_feature_statistics(
            participants[f"attentive_{name}"].to_numpy(float),
            participants[f"distracted_{name}"].to_numpy(float),
            differences[:, index],
            zero_method=str(settings["wilcoxon_zero_method"]),
        ))
        row["bootstrap_mean_difference_ci_low"] = float(ci_low[index])
        row["bootstrap_mean_difference_ci_high"] = float(ci_high[index])
        rows.append(row)
    result = pd.DataFrame(rows)
    result["fdr_q_value"] = benjamini_hochberg(result["wilcoxon_p_value"])
    result["fdr_significant"] = result["fdr_q_value"] < float(settings["fdr_alpha"])
    return result


def compute_experiment_feature_statistics(
    participants: pd.DataFrame,
    settings: dict[str, Any],
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Deney sonuçlarını ana FDR ailesine katmadan keşifsel duyarlılık olarak üretir."""
    schema = features or feature_names()
    rows = []
    for experiment, group in participants.groupby("experiment", sort=True):
        for name in schema:
            differences = group[f"difference_{name}"].to_numpy(float)
            statistics = _single_feature_statistics(
                group[f"attentive_{name}"].to_numpy(float),
                group[f"distracted_{name}"].to_numpy(float),
                differences,
                zero_method=str(settings["wilcoxon_zero_method"]),
            )
            rows.append({
                "analysis_label": "exploratory_experiment_sensitivity",
                "experiment": int(experiment),
                "feature": name,
                "mean_difference": statistics["mean_difference"],
                "median_difference": statistics["median_difference"],
                "cohens_dz": statistics["cohens_dz"],
                "rank_biserial_correlation": statistics["rank_biserial_correlation"],
                "wilcoxon_p_value": statistics["wilcoxon_p_value"],
                "wilcoxon_warnings": statistics["wilcoxon_warnings"],
                "n_participants": statistics["n_participants"],
                "effect_direction": statistics["effect_direction"],
            })
    return pd.DataFrame(rows)


def feature_quality_summary(
    windows: pd.DataFrame,
    participants: pd.DataFrame,
    settings: dict[str, Any],
    features: list[str] | None = None,
) -> list[dict[str, Any]]:
    schema = features or feature_names()
    threshold = float(settings["low_variance_relative_threshold"])
    multiplier = float(settings["outlier_iqr_multiplier"])
    rows = []
    for name in schema:
        window_values = windows[name].to_numpy(float)
        participant_differences = participants[f"difference_{name}"].to_numpy(float)
        variance = float(np.var(window_values))
        mean_abs = float(np.mean(np.abs(window_values)))
        relative_variance = variance / max(mean_abs * mean_abs, np.finfo(float).tiny)
        q25, q75 = np.quantile(participant_differences, [0.25, 0.75])
        iqr = float(q75 - q25)
        lower, upper = q25 - multiplier * iqr, q75 + multiplier * iqr
        outlier_mask = (participant_differences < lower) | (participant_differences > upper)
        outlier_keys = sorted(participants.loc[outlier_mask, "participant_key"].astype(str))
        rows.append({
            "feature": name,
            "dtype": str(windows[name].dtype),
            "window_variance": variance,
            "relative_variance": relative_variance,
            "very_low_variance": bool(relative_variance <= threshold),
            "participant_difference_outlier_count": len(outlier_keys),
            "participant_difference_outlier_keys": ";".join(outlier_keys) or "none",
        })
    return rows


def high_correlation_pairs(
    participants: pd.DataFrame,
    threshold: float,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    schema = features or feature_names()
    difference_columns = [f"difference_{name}" for name in schema]
    renamed = participants[difference_columns].rename(
        columns=dict(zip(difference_columns, schema, strict=True))
    )
    correlation = renamed.corr(method="spearman")
    rows = []
    for first_index, first in enumerate(schema):
        for second in schema[first_index + 1:]:
            rho = float(correlation.loc[first, second])
            if np.isfinite(rho) and abs(rho) >= threshold:
                rows.append({
                    "feature_1": first,
                    "feature_2": second,
                    "spearman_rho": rho,
                    "absolute_spearman_rho": abs(rho),
                })
    pairs = pd.DataFrame(
        rows,
        columns=("feature_1", "feature_2", "spearman_rho", "absolute_spearman_rho"),
    )
    if not pairs.empty:
        pairs = pairs.sort_values(
            ["absolute_spearman_rho", "feature_1", "feature_2"],
            ascending=[False, True, True], kind="mergesort",
        ).reset_index(drop=True)
    return correlation, pairs


def write_csv_atomic(frame: pd.DataFrame, path: str | Path) -> None:
    output = Path(path)
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(f"Önceki geçici EDA çıktısı mevcut: {temporary.name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_csv(temporary, index=False, lineterminator="\n", float_format="%.17g")
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def write_json_atomic(payload: dict[str, Any], path: str | Path) -> None:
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
