from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pandas as pd
import pytest

import bbbd_eeg.full_soft_voting as module
from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError


def _config() -> dict:
    return deepcopy(load_config("configs/default.yaml"))


def test_full_signature_is_deterministic_and_protocol_bound() -> None:
    settings = _config()["soft_voting_pilot"]
    first = module.full_soft_voting_run_signature(settings)
    assert first == module.full_soft_voting_run_signature(settings)
    changed = deepcopy(settings)
    changed["selection_tolerance"] = 2e-6
    assert first != module.full_soft_voting_run_signature(changed)


def test_plan_has_58_folds_67_candidates_and_no_fit_or_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        module, "discover_outer_folds",
        lambda *_: [(fold, f"exp{2 if fold < 30 else 3}_sub-{fold:02d}") for fold in range(58)],
    )
    monkeypatch.setattr(module, "_source_snapshot", lambda *_: {"sources": "valid"})
    counts = {fold: 1_399 for fold in range(58)}
    counts[0] += module.EXPECTED_PREDICTION_ROWS - sum(counts.values())
    monkeypatch.setattr(module, "_source_prediction_counts", lambda *_: counts)
    result = module.validate_full_soft_voting_plan(_config())
    assert result["outer_fold_count"] == 58
    assert result["weight_candidate_count"] == 67
    assert result["selection_result_row_count"] == 3_886
    assert result["selected_weight_row_count"] == 58
    assert result["metric_row_count"] == 58
    assert result["expected_outer_prediction_count"] == 81_152
    assert result["base_model_fit_count"] == 0
    assert result["calibration_cross_fit_count"] == 870
    assert result["final_calibrator_fit_count"] == 0
    assert result["ensemble_fit_count"] == 0
    assert result["writes_or_fits_performed"] == 0


def test_valid_fold_returns_verified_exists_without_any_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "verify_full_soft_voting_fold", lambda *_args, **_kwargs: {
        "test_participant_key": "exp2_sub-01"
    })
    monkeypatch.setattr(
        module, "_cross_fitted_calibrated_oof",
        lambda *_: pytest.fail("valid checkpoint must not fit calibrators"),
    )
    result = module.run_full_soft_voting_fold(_config(), 0, expected_count=1)
    assert result["status"] == "VERIFIED_EXISTS"
    assert result["base_model_fit_count"] == 0
    assert result["calibration_cross_fit_count"] == 0
    assert result["final_calibrator_fit_count"] == 0
    assert result["ensemble_fit_count"] == 0


def test_full_module_has_no_base_model_or_final_calibrator_fit_path() -> None:
    source = Path(module.__file__).read_text(encoding="utf-8")
    assert "fit_pipeline" not in source
    assert "train_model" not in source
    assert "source_features" not in source
    assert "fit_calibrator(" not in source


def test_markerless_cleanup_is_explicit_and_preserves_fold_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {
        "selection": tmp_path / "selection.csv",
        "selected": tmp_path / "selected.csv",
        "metrics": tmp_path / "metrics.csv",
        "summary": tmp_path / "summary.json",
        "predictions": tmp_path / "predictions.csv",
        "comparison_figure": tmp_path / "comparison.png",
        "weights_figure": tmp_path / "weights.png",
        "complete": tmp_path / "complete.json",
    }
    monkeypatch.setattr(module, "_combined_paths", lambda: paths)
    for name, path in paths.items():
        if name != "complete":
            path.write_text("stale", encoding="utf-8")
    fold_file = tmp_path / "fold_000" / "complete.json"
    fold_file.parent.mkdir()
    fold_file.write_text("preserve", encoding="utf-8")
    removed = module.cleanup_markerless_combined_outputs()
    assert len(removed) == 7
    assert fold_file.read_text(encoding="utf-8") == "preserve"
    assert not any(path.exists() for name, path in paths.items() if name != "complete")


def test_windows_safe_atomic_figure_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = tmp_path / "figure.png"
    calls: list[str] = []
    real_fsync = module.os.fsync
    real_replace = module.os.replace

    def fsync(descriptor: int) -> None:
        calls.append("fsync")
        real_fsync(descriptor)

    def replace(source, destination) -> None:
        assert calls[-1] == "fsync"
        calls.append("replace")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "fsync", fsync)
    monkeypatch.setattr(module.os, "replace", replace)
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    module._save_figure_atomic(figure, output)
    plt.close(figure)
    assert calls == ["fsync", "replace"]
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert not Path(str(output) + ".partial").exists()


def test_corrupt_combined_marker_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = module._combined_paths()
    paths = {name: tmp_path / path.name for name, path in paths.items()}
    paths["complete"].write_text(
        json.dumps({"completion_status": "INCOMPLETE"}), encoding="utf-8"
    )
    monkeypatch.setattr(module, "_combined_paths", lambda: paths)
    with pytest.raises(CorruptCheckpointError, match="completion"):
        module.verify_full_soft_voting_complete(_config())


def test_weight_statistics_counts_active_models_and_zero_weights() -> None:
    frame = pd.DataFrame({
        "outer_fold": [0, 1, 2, 3],
        "experiment": [2, 2, 3, 3],
        "weight_id": ["A", "B", "C", "D"],
        "w_lr": [1.0, 0.5, 1 / 3, 0.0],
        "w_svm": [0.0, 0.5, 1 / 3, 0.0],
        "w_rf": [0.0, 0.0, 1 / 3, 1.0],
    })
    result = module._weight_statistics(frame)
    assert result["single_model_corner_fold_count"] == 2
    assert result["two_active_model_fold_count"] == 1
    assert result["three_active_model_fold_count"] == 1
    assert result["exact_uniform_fold_count"] == 1
    assert result["zero_weight_frequencies"]["linear_svm"] == 2


def test_second_run_reports_zero_fits_and_preserves_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "validate_full_soft_voting_plan", lambda *_: {"status": "PLAN_VALID"})
    monkeypatch.setattr(module, "_source_snapshot", lambda *_: {"same": "hash"})
    monkeypatch.setattr(module, "cleanup_markerless_combined_outputs", lambda: [])
    monkeypatch.setattr(module, "_source_prediction_counts", lambda *_: {fold: 1 for fold in range(58)})
    monkeypatch.setattr(
        module, "discover_outer_folds",
        lambda *_: [(fold, f"p{fold}") for fold in range(58)],
    )
    monkeypatch.setattr(module, "run_full_soft_voting_fold", lambda *_args, **_kwargs: {
        "status": "VERIFIED_EXISTS", "calibration_cross_fit_count": 0,
        "convergence_warning_count": 0, "participant_overlap_count": 0,
    })
    monkeypatch.setattr(module, "finalize_full_soft_voting", lambda *_args, **_kwargs: {
        "status": "VERIFIED_COMPLETE"
    })
    result = module.run_full_soft_voting(_config(), confirmed=True, report_progress=False)
    assert result["fold_status_counts"] == {"COMPLETED": 0, "VERIFIED_EXISTS": 58}
    assert result["finalization"] == "VERIFIED_COMPLETE"
    assert result["base_model_fit_count"] == 0
    assert result["calibration_cross_fit_count"] == 0
    assert result["final_calibrator_fit_count"] == 0
    assert result["ensemble_fit_count"] == 0
    assert result["source_hashes_unchanged"] is True
