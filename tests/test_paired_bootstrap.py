from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError
import bbbd_eeg.paired_bootstrap as module


def _settings(*, resamples: int = 200) -> dict:
    result = deepcopy(load_config()["soft_voting_bootstrap"])
    result["bootstrap_resamples"] = resamples
    return result


def _comparison(source_id: str, fold: int = 0, participant: str = "exp2_sub-01") -> dict:
    return {
        "outer_fold": fold,
        "test_participant_key": participant,
        "comparison_id": source_id,
        "weight_id": source_id.upper(),
        **{metric: 0.1 + index / 100 for index, metric in enumerate(module.METRICS)},
    }


def _payload(fold: int = 0, participant: str = "exp2_sub-01") -> dict:
    return {
        "outer_fold": fold,
        "test_participant_key": participant,
        "comparisons": [
            _comparison(source, fold, participant) for source in module.SOURCE_METHOD_ORDER
        ],
    }


def _marker(fold: int = 0, participant: str = "exp2_sub-01") -> dict:
    return {
        "completion_status": "COMPLETE",
        "outer_fold": fold,
        "test_participant_key": participant,
    }


def _synthetic_canonical() -> pd.DataFrame:
    rows = []
    for fold in range(58):
        experiment = 2 if fold < 30 else 3
        participant = f"exp{experiment}_sub-{fold + 1:02d}"
        for method_index, method in enumerate(module.METHOD_ORDER):
            base = fold / 1000 + method_index / 100
            rows.append({
                "outer_fold": fold,
                "participant_key": participant,
                "experiment": experiment,
                "method_id": method,
                "source_method_id": module.SOURCE_METHOD_ORDER[method_index],
                "weight_id": f"W{method_index}",
                **{metric: base + index / 1000 for index, metric in enumerate(module.METRICS)},
            })
    return pd.DataFrame(rows, columns=module.CANONICAL_COLUMNS)


def test_explicit_canonical_mapping_and_deterministic_order() -> None:
    payload = _payload()
    payload["comparisons"] = list(reversed(payload["comparisons"]))
    rows = module._validate_fold_comparisons(payload, _marker(), 0)
    assert [row["method_id"] for row in rows] == list(module.METHOD_ORDER)
    assert rows[0]["source_method_id"] == "selected_soft_voting"
    assert rows[1]["source_method_id"] == "exact_uniform_voting"


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_exactly_five_methods_are_required(change: str) -> None:
    payload = _payload()
    if change == "missing":
        payload["comparisons"].pop()
    else:
        payload["comparisons"].append(_comparison("unknown"))
    with pytest.raises(CorruptCheckpointError, match="beş yöntem"):
        module._validate_fold_comparisons(payload, _marker(), 0)


def test_duplicate_method_is_rejected() -> None:
    payload = _payload()
    payload["comparisons"][-1] = deepcopy(payload["comparisons"][0])
    with pytest.raises(CorruptCheckpointError, match="duplicate method"):
        module._validate_fold_comparisons(payload, _marker(), 0)


def test_fold_or_participant_mismatch_is_rejected() -> None:
    payload = _payload()
    payload["test_participant_key"] = "exp2_sub-02"
    with pytest.raises(CorruptCheckpointError, match="metadata uyuşmazlığı"):
        module._validate_fold_comparisons(payload, _marker(), 0)


def test_nonfinite_metric_is_rejected() -> None:
    payload = _payload()
    payload["comparisons"][0]["brier"] = np.nan
    with pytest.raises(CorruptCheckpointError, match="sonlu olmayan"):
        module._validate_fold_comparisons(payload, _marker(), 0)


def test_fold_marker_ensemble_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "fold_000"
    root.mkdir()
    metrics_path = root / "ensemble_metrics.json"
    metrics_path.write_text(json.dumps(_payload()), encoding="utf-8")
    marker = _marker()
    marker["full_soft_voting_run_signature"] = "signature"
    marker["file_sha256"] = {"ensemble_metrics.json": "wrong"}
    marker_path = root / "complete.json"
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    marker_hash = hashlib.sha256(marker_path.read_bytes()).hexdigest()
    with pytest.raises(CorruptCheckpointError, match="ensemble_metrics hash"):
        module._read_fold_metrics(tmp_path, 0, marker_hash, "signature")


@pytest.mark.requires_outputs("outputs/checkpoints/full_soft_voting_complete.json")
def test_real_fold_sources_produce_290_deterministic_rows() -> None:
    config = load_config()
    first, first_payload, first_provenance = module.build_canonical_source(config)
    second, second_payload, second_provenance = module.build_canonical_source(config)
    assert len(first) == 290
    assert first["participant_key"].nunique() == 58
    assert not first.duplicated(["participant_key", "method_id"]).any()
    assert first.groupby("outer_fold")["method_id"].apply(
        lambda values: list(values) == list(module.METHOD_ORDER)
    ).all()
    assert first_payload == second_payload
    assert first_provenance == second_provenance
    assert first_provenance["selected_metrics_crosscheck"]["row_count"] == 58
    assert first_provenance["summary_crosscheck"]["mean_count_checked"] == 60


@pytest.mark.requires_outputs("outputs/checkpoints/full_soft_voting_complete.json")
def test_selected_crosscheck_detects_scientific_mismatch(tmp_path: Path) -> None:
    config = load_config()
    canonical, _, _ = module.build_canonical_source(config)
    source = pd.read_csv(config["soft_voting_bootstrap"]["selected_metrics_crosscheck"])
    source.loc[0, "brier"] += 0.01
    path = tmp_path / "selected.csv"
    source.to_csv(path, index=False, lineterminator="\n")
    settings = deepcopy(config["soft_voting_bootstrap"])
    settings["selected_metrics_crosscheck"] = str(path)
    settings["selected_metrics_crosscheck_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(CorruptCheckpointError, match="metrik uyuşmazlığı"):
        module._crosscheck_selected(canonical, settings)


def test_bootstrap_is_participant_paired_deterministic_and_has_180_rows() -> None:
    canonical = _synthetic_canonical()
    settings = _settings()
    first = module.compute_bootstrap_results(canonical, settings)
    second = module.compute_bootstrap_results(canonical, settings)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert len(first) == 180
    assert (first["participant_count"] == first["scope"].map({
        "overall": 58, "experiment_2": 30, "experiment_3": 28,
    })).all()
    assert (first["bootstrap_resamples"] == 200).all()
    assert (first["seed"] == 20_261_022).all()
    assert (first["analysis_role"] == "primary").sum() == 1


def test_metric_direction_orients_lower_and_higher_metrics() -> None:
    canonical = _synthetic_canonical()
    result = module.compute_bootstrap_results(canonical, _settings(resamples=50))
    rows = result.loc[
        (result["comparison_id"] == "selected_soft_voting_vs_calibrated_lr")
        & (result["scope"] == "overall")
    ].set_index("metric")
    assert rows.loc["brier", "oriented_improvement"] == pytest.approx(
        -rows.loc["brier", "raw_delta_mean"]
    )
    assert rows.loc["roc_auc", "oriented_improvement"] == pytest.approx(
        rows.loc["roc_auc", "raw_delta_mean"]
    )


def test_ties_and_decision_labels_use_fixed_tolerance() -> None:
    canonical = _synthetic_canonical()
    selected = canonical["method_id"] == "selected_soft_voting"
    lr = canonical["method_id"] == "calibrated_lr"
    canonical.loc[selected, "brier"] = canonical.loc[lr, "brier"].to_numpy() + 1e-13
    result = module.compute_bootstrap_results(canonical, _settings(resamples=50))
    primary = result.loc[result["analysis_role"] == "primary"].iloc[0]
    assert primary["tie_count"] == 58
    assert primary["decision_label"] == "reference_supported"


def test_overall_bootstrap_preserves_30_28_strata() -> None:
    deltas = np.r_[np.zeros(30), np.ones(28)]
    experiments = np.r_[np.full(30, 2), np.full(28, 3)]
    distribution = module._bootstrap_means(
        deltas, experiments, scope="overall", resamples=100, seed=1
    )
    assert np.all(distribution == pytest.approx(28 / 58))


def test_heterogeneity_is_exp3_minus_exp2_and_deterministic() -> None:
    canonical = _synthetic_canonical()
    first = module.compute_primary_heterogeneity(canonical, _settings())
    second = module.compute_primary_heterogeneity(canonical, _settings())
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    row = first.iloc[0]
    assert row["experiment_3_minus_experiment_2"] == pytest.approx(
        row["experiment_3_raw_delta_mean"] - row["experiment_2_raw_delta_mean"]
    )


def test_primary_interpretation_does_not_claim_superiority_when_ci_contains_zero() -> None:
    row = pd.Series({"raw_delta_ci_lower": -0.01, "raw_delta_ci_upper": 0.02})
    assert "güvenilir Brier üstünlüğü gösterilmedi" in module._primary_statement(row)


@pytest.mark.requires_outputs("outputs/checkpoints/full_soft_voting_complete.json")
def test_plan_reports_verified_sources_and_no_fit_or_write() -> None:
    plan = module.validate_bootstrap_plan(load_config())
    assert plan["status"] == "PLAN_VALID"
    assert plan["source_mode"] == "VERIFIED_FOLD_CHECKPOINT_METRICS"
    assert plan["source_json_count"] == 58
    assert plan["canonical_row_count"] == 290
    assert plan["methods_per_fold"] == 5
    assert plan["selected_csv_crosscheck_rows"] == 58
    assert plan["bootstrap_result_row_count"] == 180
    assert plan["model_fit_count"] == 0
    assert plan["calibrator_fit_count"] == 0
    assert plan["ensemble_fit_count"] == 0
    assert plan["writes_or_recomputations_performed"] == 0


def test_module_has_no_model_calibrator_or_ensemble_fit_path() -> None:
    source = Path(module.__file__).read_text(encoding="utf-8")
    assert ".fit(" not in source
    assert "fit_calibrator" not in source
    assert "fit_pipeline" not in source


def test_markerless_cleanup_is_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = {name: tmp_path / path.name for name, path in module._paths().items()}
    monkeypatch.setattr(module, "_paths", lambda: paths)
    unrelated = tmp_path / "unrelated.partial"
    unrelated.write_text("keep", encoding="utf-8")
    for name, path in paths.items():
        if name != "complete":
            path.write_text("stale", encoding="utf-8")
    removed = module.cleanup_markerless_outputs()
    assert len(removed) == 5
    assert unrelated.read_text(encoding="utf-8") == "keep"


@pytest.mark.requires_outputs("outputs/checkpoints/full_soft_voting_complete.json")
def test_source_files_are_not_modified_by_canonical_build() -> None:
    config = load_config()
    settings = config["soft_voting_bootstrap"]
    paths = [
        Path(settings["full_soft_voting_complete"]),
        Path(settings["selected_metrics_crosscheck"]),
        Path(settings["full_soft_voting_summary"]),
        *sorted(Path(settings["full_soft_voting_checkpoint_root"]).glob("fold_*/ensemble_metrics.json")),
    ]
    before = {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    module.build_canonical_source(config)
    after = {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    assert before == after
