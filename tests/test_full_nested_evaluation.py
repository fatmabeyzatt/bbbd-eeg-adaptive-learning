"""Tam nested LOSO planı, imzası ve bilimsel checkpoint eşleme testleri."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bbbd_eeg.config import load_config
from bbbd_eeg.full_nested_evaluation import (
    _bootstrap_mean_ci,
    _checkpoint_expected_counts,
    _finalizing_csv,
    _participant_and_recording_frames,
    _row_mapping_sha256,
    build_run_signature,
    require_all_checkpoints,
    run_outer_fold,
    source_hashes,
    validate_fold_checkpoint_against_sources,
    verify_full_loso_complete,
)
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, file_sha256


def _cli_symbols() -> dict[str, object]:
    return runpy.run_path(str(Path("scripts/08_run_full_loso.py")))


def test_cli_requires_confirmations_and_valid_fold() -> None:
    symbols = _cli_symbols()
    validate = symbols["validate_cli_args"]
    base = {
        "validate_plan": False,
        "fold": None,
        "all": False,
        "confirm_fold_run": False,
        "confirm_full_loso": False,
    }
    with pytest.raises(ValueError, match="confirm-fold-run"):
        validate(SimpleNamespace(**(base | {"fold": 0})))
    with pytest.raises(ValueError, match="0–57"):
        validate(SimpleNamespace(**(base | {"fold": 58, "confirm_fold_run": True})))
    with pytest.raises(ValueError, match="confirm-full-loso"):
        validate(SimpleNamespace(**(base | {"all": True})))
    with pytest.raises(SystemExit):
        symbols["build_parser"]().parse_args(["--fold", "0", "--all"])


def test_run_signature_is_deterministic_and_ignores_paths() -> None:
    config = load_config("configs/default.yaml")
    full = deepcopy(config["full_loso"])
    nested = config["nested_benchmark"]
    first = build_run_signature(full, nested)
    assert build_run_signature(deepcopy(full), deepcopy(nested)) == first
    full["checkpoint_root"] = "some/other/output"
    full["source_features"] = "portable/features.csv"
    full["runtime_note"] = "ignored"
    assert build_run_signature(full, nested) == first


def test_run_signature_changes_with_scientific_config() -> None:
    config = load_config("configs/default.yaml")
    full = deepcopy(config["full_loso"])
    first = build_run_signature(full, config["nested_benchmark"])
    full["random_seed"] += 1
    assert build_run_signature(full, config["nested_benchmark"]) != first


def test_expected_fold_counts_cover_sixty_inner_results() -> None:
    assert _checkpoint_expected_counts(79_928, 1_224) == {
        "inner_result_rows": 60,
        "selected_candidate_count": 3,
        "oof_rows": 79_928,
        "oof_array_count": 12,
        "outer_prediction_rows": 3_672,
        "fold_metric_model_count": 3,
    }


def _scientific_checkpoint(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "features.csv"
    frame = pd.DataFrame({
        "window_id": ["dev-a", "dev-b", "test-a", "test-b"],
        "participant_key": ["p-dev", "p-dev", "p-test", "p-test"],
        "condition": ["attentive", "distracted_dual_task"] * 2,
    })
    frame.to_csv(source, index=False)
    inner = tmp_path / "inner.csv"
    pd.DataFrame({
        "outer_fold": [0], "participant_key": ["p-dev"], "inner_fold": [3]
    }).to_csv(inner, index=False)
    folder = tmp_path / "fold_000"
    folder.mkdir()
    indices = np.array([0, 1], dtype=np.int64)
    np.savez_compressed(
        folder / "selected_inner_oof_scores.npz",
        source_row_index=indices,
        y_true=np.array([0, 1], dtype=np.int8),
        inner_fold=np.array([3, 3], dtype=np.int8),
        logistic_regression_score=np.array([0.2, 0.8]),
        linear_svm_score=np.array([-0.4, 0.4]),
        random_forest_score=np.array([0.3, 0.7]),
        model_names=np.asarray(["logistic_regression", "linear_svm", "random_forest"]),
        score_types=np.asarray(["probability", "decision_function", "probability"]),
        selected_candidate_ids=np.asarray(["LR01", "SVM01", "RF02"]),
        run_signature=np.asarray("signature"),
        source_features_sha256=np.asarray("f" * 64),
        row_mapping_sha256=np.asarray(
            _row_mapping_sha256(indices, np.asarray(["dev-a", "dev-b"]))
        ),
    )
    prediction_rows = []
    for model, score_type in (
        ("logistic_regression", "probability"),
        ("linear_svm", "decision_function"),
        ("random_forest", "probability"),
    ):
        for window_id, score in (("test-a", 0.2), ("test-b", 0.8)):
            prediction_rows.append({
                "participant_key": "p-test", "window_id": window_id,
                "model_name": model, "score_type": score_type, "score": score,
            })
    pd.DataFrame(prediction_rows).to_csv(folder / "outer_predictions.csv", index=False)
    return folder, source, inner


def test_oof_and_outer_predictions_match_source_manifests(tmp_path: Path) -> None:
    folder, source, inner = _scientific_checkpoint(tmp_path)
    result = validate_fold_checkpoint_against_sources(
        folder, fold=0, test_participant_key="p-test",
        source_features=source, inner_manifest=inner,
    )
    assert result == {
        "oof_rows": 2,
        "outer_prediction_rows": 6,
        "participant_overlap_count": 0,
        "window_overlap_count": 0,
    }


@pytest.mark.parametrize("field", ["y_true", "inner_fold"])
def test_oof_label_and_inner_fold_mismatch_are_rejected(
    tmp_path: Path, field: str
) -> None:
    folder, source, inner = _scientific_checkpoint(tmp_path)
    path = folder / "selected_inner_oof_scores.npz"
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    arrays[field] = np.array([1, 1], dtype=np.int8)
    np.savez_compressed(path, **arrays)
    with pytest.raises(RuntimeError, match="CORRUPT_CHECKPOINT"):
        validate_fold_checkpoint_against_sources(
            folder, fold=0, test_participant_key="p-test",
            source_features=source, inner_manifest=inner,
        )


def test_outer_training_window_in_predictions_is_rejected(tmp_path: Path) -> None:
    folder, source, inner = _scientific_checkpoint(tmp_path)
    predictions = pd.read_csv(folder / "outer_predictions.csv")
    predictions.loc[0, "window_id"] = "dev-a"
    predictions.to_csv(folder / "outer_predictions.csv", index=False)
    with pytest.raises(RuntimeError, match="outer prediction window"):
        validate_fold_checkpoint_against_sources(
            folder, fold=0, test_participant_key="p-test",
            source_features=source, inner_manifest=inner,
        )


@pytest.mark.requires_outputs("outputs/features/features.csv")
def test_verified_checkpoint_skips_model_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config("configs/default.yaml")
    marker = {"test_participant_key": "exp2_sub-01"}
    monkeypatch.setattr(
        "bbbd_eeg.full_nested_evaluation.verify_checkpoint", lambda *args, **kwargs: marker
    )
    monkeypatch.setattr(
        "bbbd_eeg.full_nested_evaluation.validate_fold_checkpoint_against_sources",
        lambda *args, **kwargs: {"participant_overlap_count": 0, "window_overlap_count": 0},
    )
    monkeypatch.setattr(
        "bbbd_eeg.full_nested_evaluation.load_pilot_frame",
        lambda *args, **kwargs: pytest.fail("VERIFIED_EXISTS kaynak feature yüklememeli"),
    )
    result = run_outer_fold(0, config["full_loso"], config["nested_benchmark"])
    assert result["status"] == "VERIFIED_EXISTS"
    assert result["model_fit_count"] == 0


def test_source_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("changed\n", encoding="utf-8")
    settings = {
        "source_features": source, "outer_manifest": source, "inner_manifest": source,
        "source_features_sha256": "0" * 64,
        "outer_manifest_sha256": "0" * 64,
        "inner_manifest_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="SHA-256"):
        source_hashes(settings)


@pytest.mark.requires_outputs("outputs/features/features.csv")
def test_finalization_requires_all_58_valid_checkpoints(tmp_path: Path) -> None:
    config = load_config("configs/default.yaml")
    full = deepcopy(config["full_loso"])
    full["checkpoint_root"] = str(tmp_path / "checkpoints")
    with pytest.raises(RuntimeError, match="fold 0"):
        require_all_checkpoints(full, config["nested_benchmark"])


def test_participant_and_recording_aggregation_preserves_score_semantics() -> None:
    rows = []
    candidate_ids = {
        "logistic_regression": "LR01", "linear_svm": "SVM01", "random_forest": "RF02"
    }
    score_types = {
        "logistic_regression": "probability", "linear_svm": "decision_function",
        "random_forest": "probability",
    }
    for outer_fold, participant in enumerate(("exp2_sub-01", "exp3_sub-01")):
        for model in candidate_ids:
            for label, suffix in ((0, "att"), (1, "dist")):
                score = (-0.4 if label == 0 else 0.4) if model == "linear_svm" else (
                    0.2 if label == 0 else 0.8
                )
                rows.append({
                    "outer_fold": outer_fold, "participant_key": participant,
                    "experiment": outer_fold + 2,
                    "recording_key": f"{participant}-{suffix}",
                    "window_id": f"{participant}-{model}-{suffix}", "y_true": label,
                    "model_name": model, "selected_candidate_id": candidate_ids[model],
                    "y_pred": label, "score": score, "score_type": score_types[model],
                })
    participants, recordings = _participant_and_recording_frames(pd.DataFrame(rows))
    assert len(participants) == 6
    assert len(recordings) == 12
    assert set(participants["balanced_accuracy"]) == {1.0}
    assert set(recordings.loc[
        recordings["model_name"] == "linear_svm", "decision_threshold"
    ]) == {0.0}
    assert set(recordings.loc[
        recordings["model_name"] != "linear_svm", "decision_threshold"
    ]) == {0.5}


def test_participant_bootstrap_is_deterministic() -> None:
    values = np.linspace(0.4, 0.9, 58)
    first = _bootstrap_mean_ci(values, iterations=5_000, seed=42, confidence_level=0.95)
    second = _bootstrap_mean_ci(values, iterations=5_000, seed=42, confidence_level=0.95)
    assert first == second
    assert first[0] < values.mean() < first[1]


def test_finalizing_csv_promotes_atomically_on_windows(tmp_path: Path) -> None:
    output = tmp_path / "result.csv"
    _finalizing_csv(pd.DataFrame({"value": [1, 2]}), output)
    assert pd.read_csv(output)["value"].tolist() == [1, 2]
    assert not Path(str(output) + ".finalizing").exists()


def test_valid_full_marker_is_verified_without_rewriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    outputs = {
        "inner": tmp_path / "inner.csv", "selected": tmp_path / "selected.csv",
        "participant": tmp_path / "participant.csv", "recording": tmp_path / "recording.csv",
        "summary": tmp_path / "summary.json", "predictions": tmp_path / "predictions.csv",
        "comparison_figure": tmp_path / "comparison.png",
        "variability_figure": tmp_path / "variability.png",
    }
    for name, path in outputs.items():
        path.write_bytes(f"stable-{name}\n".encode())
    marker = {
        "completion_status": "COMPLETE", "validated_fold_count": 58,
        "run_signature": "signature", "source_hashes": {"features": "f"},
        "combined_file_sha256": {name: file_sha256(path) for name, path in outputs.items()},
    }
    marker_path = tmp_path / "outputs/checkpoints/full_loso_complete.json"
    marker_path.parent.mkdir(parents=True)
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(
        "bbbd_eeg.full_nested_evaluation._final_output_paths", lambda: outputs
    )
    monkeypatch.setattr(
        "bbbd_eeg.full_nested_evaluation.build_run_signature", lambda *args: "signature"
    )
    monkeypatch.setattr(
        "bbbd_eeg.full_nested_evaluation.source_hashes", lambda *args: {"features": "f"}
    )
    expected = {
        "inner.csv": 3_480, "selected.csv": 174, "participant.csv": 174,
        "recording.csv": 1_764, "predictions.csv": 243_456,
    }
    monkeypatch.setattr(
        "bbbd_eeg.full_nested_evaluation.csv_row_count",
        lambda path: expected[Path(path).name],
    )
    before = {name: path.read_bytes() for name, path in outputs.items()}
    assert verify_full_loso_complete({}, {}) == marker
    assert {name: path.read_bytes() for name, path in outputs.items()} == before
    outputs["predictions"].write_text("corrupt\n", encoding="utf-8")
    with pytest.raises(CorruptCheckpointError, match="predictions"):
        verify_full_loso_complete({}, {})
