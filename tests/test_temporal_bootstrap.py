from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bbbd_eeg.temporal_bootstrap as temporal
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, atomic_bytes, file_sha256


def _settings(resamples: int = 400) -> dict:
    return {
        "protocol_version": temporal.PROTOCOL,
        "analysis_schema_version": 1,
        "participant_metrics": "participant.csv",
        "participant_metrics_sha256": "p",
        "full_temporal_summary": "summary.json",
        "full_temporal_summary_sha256": "s",
        "full_temporal_complete": "complete.json",
        "full_temporal_complete_sha256": "c",
        "recording_metrics": "recordings.csv",
        "recording_metrics_sha256": "r",
        "full_temporal_run_signature": "full-signature",
        "temporal_config_sha256": "temporal-config",
        "bootstrap_resamples": resamples,
        "confidence_level": 0.95,
        "seed": 20_261_023,
        "ci_method": "percentile",
        "tie_tolerance": 1.0e-12,
        "validation_tolerance": 1.0e-12,
    }


def _canonical() -> pd.DataFrame:
    rows = []
    for index in range(58):
        experiment = 2 if index < 30 else 3
        participant = f"exp{experiment}_sub-{index + 1:02d}"
        experiment_bonus = 0.02 if experiment == 3 else 0.0
        values = {
            "selected_temporal": {
                "recording_balanced_accuracy": 0.65 + experiment_bonus,
                "attentive_false_alert_rate": 0.20,
                "distracted_miss_rate": 0.45,
                "distracted_detection_rate": 0.55,
                "median_first_alert_latency_seconds": np.nan if index in (0, 31) else 70.0,
                "attentive_alert_burden": 0.15,
                "distracted_alert_burden": 0.35,
            },
            "simple_persistence": {
                "recording_balanced_accuracy": 0.60,
                "attentive_false_alert_rate": 0.50,
                "distracted_miss_rate": 0.25,
                "distracted_detection_rate": 0.75,
                "median_first_alert_latency_seconds": np.nan if index == 2 else 45.0,
                "attentive_alert_burden": 0.30,
                "distracted_alert_burden": 0.50,
            },
            "instantaneous_lr": {
                "recording_balanced_accuracy": 0.50,
                "attentive_false_alert_rate": 0.95,
                "distracted_miss_rate": 0.05,
                "distracted_detection_rate": 0.95,
                "median_first_alert_latency_seconds": 8.0,
                "attentive_alert_burden": 0.35,
                "distracted_alert_burden": 0.55,
            },
        }
        for method, metrics in values.items():
            rows.append({
                "outer_fold": index,
                "participant_key": participant,
                "experiment": experiment,
                "method_id": method,
                **metrics,
            })
    return pd.DataFrame(rows).sort_values(
        ["participant_key", "method_id"], kind="mergesort"
    ).reset_index(drop=True)


def _provenance() -> dict:
    return {
        "full_temporal_run_signature": "full-signature",
        "temporal_config_sha256": "temporal-config",
        "source_snapshots": {
            "participant_metrics": {"name": "participant.csv", "sha256": "p", "size_bytes": 1, "mtime_ns": 1},
            "full_temporal_summary": {"name": "summary.json", "sha256": "s", "size_bytes": 1, "mtime_ns": 1},
            "full_temporal_complete": {"name": "complete.json", "sha256": "c", "size_bytes": 1, "mtime_ns": 1},
            "recording_metrics": {"name": "recordings.csv", "sha256": "r", "size_bytes": 1, "mtime_ns": 1},
        },
        "participant_count": 58,
        "experiment_participant_counts": {"2": 30, "3": 28},
        "source_row_count": 174,
    }


def test_overall_bootstrap_preserves_30_28_stratification_and_is_deterministic():
    deltas = np.r_[np.zeros(30), np.ones(28)]
    experiments = np.r_[np.full(30, 2), np.full(28, 3)]
    first = temporal._bootstrap_mean_deltas(
        deltas, experiments, scope="overall", resamples=200, seed=7
    )
    second = temporal._bootstrap_mean_deltas(
        deltas, experiments, scope="overall", resamples=200, seed=7
    )
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first, 28 / 58)


def test_participant_is_the_paired_sampling_unit():
    deltas = np.array([1.0, 2.0, 3.0])
    experiments = np.array([2, 2, 2])
    draws = temporal._bootstrap_mean_deltas(
        deltas, experiments, scope="experiment_2", resamples=50, seed=11
    )
    assert len(draws) == 50
    assert np.all((draws >= 1.0) & (draws <= 3.0))


def test_result_matrix_has_63_rows_one_primary_and_metric_directions():
    results, exclusions = temporal.compute_bootstrap_results(_canonical(), _settings())
    assert len(results) == 63
    assert (results.confirmatory_status == "PRIMARY_CONFIRMATORY").sum() == 1
    assert (results.confirmatory_status == "SECONDARY_EXPLORATORY").sum() == 62
    assert set(results.metric_direction) == {
        "higher_is_better", "lower_is_better", "descriptive"
    }
    descriptive = results.loc[results.metric_direction == "descriptive"]
    assert descriptive.decision.eq("DESCRIPTIVE_ONLY").all()
    assert descriptive.oriented_improvement.isna().all()
    assert set(exclusions) == {comparison[0] for comparison in temporal.COMPARISONS}
    payload = temporal._csv_bytes(
        (temporal._json_safe_record(row) for row in results.to_dict("records")),
        temporal.RESULT_COLUMNS,
    ).decode("utf-8")
    assert ",nan," not in payload.lower()


def test_raw_and_oriented_delta_and_decision_rules():
    results, _ = temporal.compute_bootstrap_results(_canonical(), _settings())
    ba = results.query(
        "comparison_id == 'selected_temporal_vs_simple_persistence' and "
        "scope == 'overall' and metric == 'recording_balanced_accuracy'"
    ).iloc[0]
    false_alert = results.query(
        "comparison_id == 'selected_temporal_vs_simple_persistence' and "
        "scope == 'overall' and metric == 'attentive_false_alert_rate'"
    ).iloc[0]
    miss = results.query(
        "comparison_id == 'selected_temporal_vs_simple_persistence' and "
        "scope == 'overall' and metric == 'distracted_miss_rate'"
    ).iloc[0]
    assert ba.raw_delta_mean > 0 and ba.oriented_improvement == ba.raw_delta_mean
    assert false_alert.raw_delta_mean < 0 and false_alert.oriented_improvement > 0
    assert miss.raw_delta_mean > 0 and miss.oriented_improvement < 0
    assert ba.decision == false_alert.decision == "SUPPORTED_CANDIDATE_BETTER"
    assert miss.decision == "SUPPORTED_REFERENCE_BETTER"
    assert temporal._decision(-0.1, 0.1) == "INCONCLUSIVE"


def test_latency_uses_pairwise_defined_subset_without_imputation():
    results, exclusions = temporal.compute_bootstrap_results(_canonical(), _settings())
    latency = results.query(
        "comparison_id == 'selected_temporal_vs_simple_persistence' and "
        "scope == 'overall' and metric == 'median_first_alert_latency_seconds'"
    ).iloc[0]
    assert latency.participant_count == 55
    assert latency.excluded_participant_count == 3
    excluded = exclusions["selected_temporal_vs_simple_persistence"]
    assert excluded["effective_participant_count"] == 55
    assert len(excluded["excluded_participant_ids"]) == 3
    assert excluded["reason"].endswith("no_imputation")
    assert latency.candidate_mean == 70.0 and latency.reference_mean == 45.0


def test_supported_conservative_tradeoff_is_not_net_superiority():
    results, _ = temporal.compute_bootstrap_results(_canonical(), _settings())
    tradeoff = temporal._tradeoff_summary(results)
    assert tradeoff["label"] == "SUPPORTED_CONSERVATIVE_TRADEOFF"
    assert tradeoff["net_superiority_claimed"] is False


def test_heterogeneity_is_experiment_3_minus_experiment_2():
    result = temporal.compute_primary_heterogeneity(_canonical(), _settings()).iloc[0]
    assert result.experiment_2_participant_count == 30
    assert result.experiment_3_participant_count == 28
    assert result.heterogeneity_delta == pytest.approx(0.02)
    assert result.decision == "SUPPORTED_DIFFERENCE"


def test_source_hash_mismatch_is_rejected():
    settings = _settings()
    snapshots = _provenance()["source_snapshots"]
    snapshots["participant_metrics"]["sha256"] = "wrong"
    with pytest.raises(CorruptCheckpointError, match="participant_metrics"):
        temporal._verify_source_hashes(settings, snapshots)


def test_method_mapping_is_explicit_not_approximate():
    assert temporal.SOURCE_METHOD_MAPPING == {
        "selected_temporal": "selected_temporal",
        "simple_persistence": "simple_persistence",
        "instantaneous_lr": "instantaneous_lr",
    }
    assert "selected" not in temporal.SOURCE_METHOD_MAPPING


def test_atomic_bytes_replaces_partial_and_leaves_no_residue(tmp_path):
    output = tmp_path / "result.csv"
    atomic_bytes(output, b"first")
    atomic_bytes(output, b"second")
    assert output.read_bytes() == b"second"
    assert not Path(str(output) + ".partial").exists()


def test_marker_last_verified_complete_and_second_run_zero_recomputation(tmp_path, monkeypatch):
    paths = {
        "comparisons": tmp_path / "comparisons.csv",
        "heterogeneity": tmp_path / "heterogeneity.csv",
        "summary": tmp_path / "summary.json",
        "forest": tmp_path / "forest.png",
        "complete": tmp_path / "complete.json",
    }
    canonical = _canonical()
    provenance = _provenance()
    config = {"temporal_bootstrap": _settings(resamples=100)}
    monkeypatch.setattr(temporal, "_paths", lambda: paths)
    monkeypatch.setattr(
        temporal, "build_canonical_source", lambda config: (canonical.copy(), provenance.copy())
    )
    monkeypatch.setattr(
        temporal, "_save_figure_atomic", lambda results, output: atomic_bytes(output, b"png")
    )
    first = temporal.run_temporal_bootstrap(config, confirmed=True)
    assert first["status"] == "COMPLETED" and first["recomputation_count"] == 1
    assert paths["complete"].stat().st_mtime_ns >= max(
        path.stat().st_mtime_ns for name, path in paths.items() if name != "complete"
    )
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    second = temporal.run_temporal_bootstrap(config, confirmed=True)
    assert second["status"] == "VERIFIED_COMPLETE"
    assert second["recomputation_count"] == 0
    assert all(second[key] == 0 for key in (
        "model_fit_count", "calibrator_fit_count", "temporal_model_fit_count", "meta_model_fit_count"
    ))
    assert hashes == {name: file_sha256(path) for name, path in paths.items()}


def test_corrupt_marker_is_rejected(tmp_path, monkeypatch):
    paths = temporal._paths()
    redirected = {name: tmp_path / path.name for name, path in paths.items()}
    redirected["complete"].write_text(
        json.dumps({"completion_status": "BROKEN"}), encoding="utf-8"
    )
    monkeypatch.setattr(temporal, "_paths", lambda: redirected)
    with pytest.raises(CorruptCheckpointError, match="completion status"):
        temporal.verify_temporal_bootstrap_complete(
            {"temporal_bootstrap": _settings()}, _canonical(), _provenance()
        )


def test_cleanup_is_scoped_to_temporal_bootstrap_artifacts(tmp_path, monkeypatch):
    paths = {name: tmp_path / f"{name}.out" for name in temporal._paths()}
    for name, path in paths.items():
        if name != "complete":
            path.write_text("stale", encoding="utf-8")
    unrelated = tmp_path / "keep.txt"
    unrelated.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(temporal, "_paths", lambda: paths)
    removed = temporal.cleanup_markerless_outputs()
    assert len(removed) == 4
    assert unrelated.read_text(encoding="utf-8") == "keep"
