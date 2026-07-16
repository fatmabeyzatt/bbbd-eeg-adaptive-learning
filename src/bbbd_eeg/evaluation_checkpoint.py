"""Tam LOSO fold sonuçları için atomik checkpoint ve bütünlük doğrulaması."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


FOLD_FILES = (
    "inner_results.csv",
    "selected_candidates.json",
    "selected_inner_oof_scores.npz",
    "outer_predictions.csv",
    "fold_metrics.json",
)


class CorruptCheckpointError(RuntimeError):
    pass


class SignatureMismatchError(RuntimeError):
    pass


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_bytes(path: str | Path, payload: bytes) -> None:
    output = Path(path)
    temporary = output.with_suffix(output.suffix + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def atomic_json(path: str | Path, payload: dict[str, Any] | list[Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_bytes(path, text.encode("utf-8"))


def atomic_csv(path: str | Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode("utf-8"))


def atomic_npz(path: str | Path, arrays: dict[str, np.ndarray]) -> None:
    output = Path(path)
    temporary = output.with_suffix(output.suffix + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def csv_row_count(path: str | Path) -> int:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def checkpoint_counts(folder: str | Path) -> dict[str, int]:
    root = Path(folder)
    with (root / "selected_candidates.json").open(encoding="utf-8") as stream:
        selected = json.load(stream)
    with (root / "fold_metrics.json").open(encoding="utf-8") as stream:
        metrics = json.load(stream)
    with np.load(root / "selected_inner_oof_scores.npz", allow_pickle=False) as npz:
        oof_rows = len(npz["source_row_index"])
        oof_arrays = len(npz.files)
    return {
        "inner_result_rows": csv_row_count(root / "inner_results.csv"),
        "selected_candidate_count": len(selected["selected_candidates"]),
        "oof_rows": oof_rows,
        "oof_array_count": oof_arrays,
        "outer_prediction_rows": csv_row_count(root / "outer_predictions.csv"),
        "fold_metric_model_count": len(metrics["models"]),
    }


def validate_oof_npz(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as npz:
        required = {
            "source_row_index", "y_true", "inner_fold", "logistic_regression_score",
            "linear_svm_score", "random_forest_score", "model_names", "score_types",
            "selected_candidate_ids", "run_signature", "source_features_sha256",
            "row_mapping_sha256",
        }
        if set(npz.files) != required:
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF NPZ dizi şeması geçersiz")
        count = len(npz["source_row_index"])
        aligned = (
            "y_true", "inner_fold", "logistic_regression_score",
            "linear_svm_score", "random_forest_score",
        )
        if any(len(npz[name]) != count for name in aligned):
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF hizalı dizi uzunlukları farklı")
        source_indices = npz["source_row_index"]
        if len(np.unique(source_indices)) != count:
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF source_row_index duplicate")
        if not set(np.unique(npz["y_true"])).issubset({0, 1}):
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF y_true etiketi geçersiz")
        if not set(np.unique(npz["inner_fold"])).issubset(set(range(5))):
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF inner_fold geçersiz")
        for name in (
            "logistic_regression_score", "linear_svm_score", "random_forest_score"
        ):
            if not np.isfinite(npz[name]).all():
                raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: OOF NaN/Inf: {name}")
        for name in ("logistic_regression_score", "random_forest_score"):
            if np.any((npz[name] < 0) | (npz[name] > 1)):
                raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: OOF probability aralığı: {name}")
        if npz["model_names"].tolist() != [
            "logistic_regression", "linear_svm", "random_forest"
        ]:
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF model sırası geçersiz")
        if npz["score_types"].tolist() != [
            "probability", "decision_function", "probability"
        ]:
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF score type sırası geçersiz")
    return {"oof_rows": count, "oof_array_count": len(required)}


def write_complete_marker(
    folder: str | Path,
    *,
    protocol_version: str,
    outer_fold: int,
    test_participant_key: str,
    run_signature: str,
    source_hashes: dict[str, str],
    model_names: list[str],
    selected_candidate_ids: dict[str, str],
) -> dict[str, Any]:
    """Bütün bilimsel dosyalar yazıldıktan sonra complete.json'ı en son üretir."""
    root = Path(folder)
    missing = [name for name in FOLD_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("Complete marker öncesi fold dosyaları eksik: " + ", ".join(missing))
    marker = {
        "protocol_version": protocol_version,
        "outer_fold": outer_fold,
        "test_participant_key": test_participant_key,
        "run_signature": run_signature,
        "source_hashes": source_hashes,
        "file_sha256": {name: file_sha256(root / name) for name in FOLD_FILES},
        "counts": checkpoint_counts(root),
        "model_names": model_names,
        "selected_candidate_ids": selected_candidate_ids,
        "completion_status": "COMPLETE",
    }
    atomic_json(root / "complete.json", marker)
    return marker


def verify_checkpoint(
    folder: str | Path,
    *,
    expected_run_signature: str,
    expected_source_hashes: dict[str, str],
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    root = Path(folder)
    marker_path = root / "complete.json"
    if not marker_path.is_file():
        return None
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT complete.json: {error}") from error
    if marker.get("run_signature") != expected_run_signature:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: fold run_signature güncel protokolle uyuşmuyor")
    if marker.get("source_hashes") != expected_source_hashes:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: kaynak hash alanları uyuşmuyor")
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: completion_status COMPLETE değil")
    for name in FOLD_FILES:
        path = root / name
        if not path.is_file():
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: dosya eksik: {name}")
        actual = file_sha256(path)
        if marker.get("file_sha256", {}).get(name) != actual:
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: SHA-256 uyuşmuyor: {name}")
    validate_oof_npz(root / "selected_inner_oof_scores.npz")
    actual_counts = checkpoint_counts(root)
    if marker.get("counts") != actual_counts:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: marker satır/dizi sayımları uyuşmuyor")
    if expected_counts:
        mismatched = {
            key: (expected, actual_counts.get(key))
            for key, expected in expected_counts.items()
            if actual_counts.get(key) != expected
        }
        if mismatched:
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: beklenen sayımlar uyuşmuyor: {mismatched}")
    return marker
