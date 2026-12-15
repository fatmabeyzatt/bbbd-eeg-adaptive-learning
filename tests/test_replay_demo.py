from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

import bbbd_eeg.replay_demo as demo
from bbbd_eeg.offline_replay import ReplayEvent, ReplayRecording
from bbbd_eeg.replay_demo import (
    CANONICAL_ORDERING,
    DemoScenarioError,
    FREE_SELECTION_ID,
    MINIMUM_HISTORY_WINDOWS,
    SCENARIO_BANNER_DISCLAIMER,
    StaleDemoManifestError,
    apply_resolved_scenario,
    atomic_write_manifest,
    build_demo_manifest_file,
    generate_demo_manifest,
    normalize_scenario_selection,
    plan_demo_scenarios,
    resolve_scenario_target,
    scenario_by_id,
    serialize_manifest,
    validate_manifest_structure,
    verify_demo_manifest_file,
    visible_scenarios,
)
from bbbd_eeg.replay_ui import (
    RecordingOption,
    ReplayController,
    build_chart_model,
    build_event_view_model,
)


SOURCE_BINDING = {
    "offline_replay_config_sha256": demo.EXPECTED_REPLAY_CONFIG_SHA256,
    "offline_replay_run_signature": demo.EXPECTED_REPLAY_RUN_SIGNATURE,
    "completion_marker_sha256": demo.EXPECTED_COMPLETION_SHA256,
    "full_temporal_predictions_sha256": demo.EXPECTED_TEMPORAL_SHA256,
    "uncertainty_predictions_sha256": demo.EXPECTED_UNCERTAINTY_SHA256,
}
THEME = {
    "normal": "#1B7F5A",
    "watch": "#B26A00",
    "sustained_distraction": "#B42318",
    "recovery": "#1769AA",
}


def _event(
    index: int,
    state: str,
    *,
    recording_id: str,
    prediction: int = 0,
    true_label: int = 0,
    alarm: bool = False,
    guidance: bool = False,
    disagreement: bool = False,
) -> ReplayEvent:
    probability = 0.75 if prediction else 0.25
    return ReplayEvent({
        "experiment_id": 2,
        "participant_id": "exp2_sub-01",
        "outer_fold": 0,
        "recording_id": recording_id,
        "window_id": f"window-{index:03d}",
        "start_sample": index * 256,
        "start_seconds": index * 2.0,
        "window_duration_seconds": 4.0,
        "stride_seconds": 2.0,
        "calibrated_lr_probability": probability,
        "instantaneous_lr_prediction": prediction,
        "selected_temporal_config_id": "T00",
        "temporal_alpha": 0.2,
        "temporal_threshold": 0.55,
        "temporal_consecutive": 3,
        "temporal_policy": "NONE",
        "smoothed_probability": probability,
        "temporal_state": state,
        "temporal_alarm_active": alarm,
        "disagreement_suppressed": False,
        "lr_normalized_entropy": 0.4,
        "lr_margin_uncertainty": 0.3,
        "calibrated_svm_probability": probability,
        "calibrated_rf_probability": probability,
        "lr_vote": prediction,
        "svm_vote": prediction,
        "rf_vote": 1 - prediction if disagreement else prediction,
        "vote_pattern": "001" if disagreement else str(prediction) * 3,
        "model_disagreement": disagreement,
        "true_label": true_label,
        "true_label_name": "distracted_dual_task" if true_label else "attentive",
        "presentation_state": "SUSTAINED_DISTRACTION" if state == "SUSTAINED_DISTRACTION" else "ATTENTIVE",
        "status_message": "test",
        "disagreement_message": "uyuşmazlık" if disagreement else None,
        "learning_guidance": "prototip guidance" if guidance else None,
    })


def _complete_recording(
    *,
    recording_id: str = "experiment-2|sub-01|task-stim01|ses-01",
    participant: str = "exp2_sub-01",
    outer_fold: int = 0,
) -> ReplayRecording:
    events = [
        _event(index, "NORMAL", recording_id=recording_id)
        for index in range(MINIMUM_HISTORY_WINDOWS)
    ]
    events.extend([
        _event(5, "NORMAL", recording_id=recording_id),
        _event(6, "WATCH", recording_id=recording_id),
        _event(
            7, "SUSTAINED_DISTRACTION", recording_id=recording_id,
            prediction=1, true_label=1, alarm=True, guidance=True,
        ),
        _event(
            8, "RECOVERY", recording_id=recording_id,
            prediction=1, true_label=1, alarm=False,
        ),
        _event(
            9, "WATCH", recording_id=recording_id,
            prediction=1, true_label=1, disagreement=True,
        ),
        _event(
            10, "SUSTAINED_DISTRACTION", recording_id=recording_id,
            prediction=0, true_label=1, alarm=True, guidance=True,
        ),
    ])
    for wrapper in events:
        wrapper.data["participant_id"] = participant
        wrapper.data["outer_fold"] = outer_fold
        wrapper.data["experiment_id"] = 2 if outer_fold < 30 else 3
    return ReplayRecording(participant, outer_fold, recording_id, tuple(events))


class FakeCatalog:
    def __init__(self, recordings: list[ReplayRecording], *, reverse: bool = False):
        self._rows: list[tuple[RecordingOption, ReplayRecording]] = []
        self._by_canonical: dict[str, ReplayRecording] = {}
        for recording in recordings:
            public_id = str(
                recording.events[0].as_dict(analysis_mode=False)["recording_id"]
            )
            option = RecordingOption(
                public_id=public_id,
                canonical_id=recording.recording_id,
            )
            self._rows.append((option, recording))
            self._by_canonical[recording.recording_id] = recording
        if reverse:
            self._rows.reverse()

    def canonical_recordings(self):
        return iter(self._rows)

    def participants(self):
        return sorted({recording.participant_id for _, recording in self._rows})

    def recording_options(self, participant_id: str):
        return [
            option for option, recording in self._rows
            if recording.participant_id == participant_id
        ]

    def recording(self, canonical_id: str):
        return self._by_canonical[canonical_id]


@pytest.fixture
def catalog() -> FakeCatalog:
    return FakeCatalog([_complete_recording()])


@pytest.fixture
def generated(catalog: FakeCatalog):
    return generate_demo_manifest(catalog, SOURCE_BINDING)


def _rehash(manifest: dict) -> dict:
    base = {
        key: deepcopy(value)
        for key, value in manifest.items()
        if key != "manifest_config_sha256"
    }
    manifest["manifest_config_sha256"] = demo._canonical_hash(base)
    return manifest


def test_protocol_uses_exact_canonical_order_and_minimum_history(generated):
    manifest, _ = generated
    assert manifest["canonical_ordering"] == CANONICAL_ORDERING
    assert manifest["minimum_history_windows"] == 5
    assert all(row["event_number"] > 5 for row in manifest["scenarios"])


def test_canonical_sorting_is_not_input_iteration_order():
    later = _complete_recording(
        recording_id="experiment-3|sub-01|task-stim01|ses-01",
        participant="exp3_sub-01",
        outer_fold=30,
    )
    earlier = _complete_recording()
    manifest, _ = generate_demo_manifest(
        FakeCatalog([earlier, later], reverse=True), SOURCE_BINDING
    )
    assert {row["outer_fold"] for row in manifest["scenarios"]} == {0}


@pytest.mark.parametrize(
    ("scenario_id", "event_number", "state"),
    [
        ("normal_context", 6, "NORMAL"),
        ("watch_context", 7, "WATCH"),
        ("sustained_guidance", 8, "SUSTAINED_DISTRACTION"),
        ("recovery_context", 9, "RECOVERY"),
        ("model_disagreement", 10, "WATCH"),
        ("analysis_prediction_limit", 11, "SUSTAINED_DISTRACTION"),
    ],
)
def test_each_scenario_selects_canonical_first_rule(
    generated, scenario_id: str, event_number: int, state: str
):
    manifest, _ = generated
    row = next(row for row in manifest["scenarios"] if row["scenario_id"] == scenario_id)
    assert row["event_number"] == event_number
    assert row["expected_temporal_state"] == state


def test_recovery_requires_prior_sustained(generated):
    manifest, _ = generated
    recovery = next(row for row in manifest["scenarios"] if row["scenario_id"] == "recovery_context")
    assert recovery["event_number"] == 9


def test_selection_reports_all_eligibility_without_performance_ranking(generated):
    manifest, eligibility = generated
    assert set(eligibility) == {row["scenario_id"] for row in manifest["scenarios"]}
    assert all(count >= 1 for count in eligibility.values())
    serialized = serialize_manifest(manifest).decode("utf-8")
    for forbidden in ("balanced_accuracy", "roc_auc", "best_participant", "worst"):
        assert forbidden not in serialized


def test_missing_candidate_is_explicit_error():
    record = ReplayRecording(
        "exp2_sub-01", 0, "only-normal",
        tuple(_event(i, "NORMAL", recording_id="only-normal") for i in range(7)),
    )
    with pytest.raises(DemoScenarioError, match="bulunamadı"):
        generate_demo_manifest(FakeCatalog([record]), SOURCE_BINDING)


def test_manifest_serialization_is_deterministic_and_label_free(generated):
    manifest, _ = generated
    assert serialize_manifest(manifest) == serialize_manifest(deepcopy(manifest))
    text = serialize_manifest(manifest).decode("utf-8")
    assert "true_label" not in text
    assert "condition:" not in text
    assert "experiment-2|" not in text
    assert "generation_timestamp" not in text


def test_source_binding_and_stale_manifest_detection(generated):
    manifest, _ = generated
    validate_manifest_structure(manifest, expected_source_binding=SOURCE_BINDING)
    stale = dict(SOURCE_BINDING)
    stale["uncertainty_predictions_sha256"] = "0" * 64
    with pytest.raises(StaleDemoManifestError, match="stale"):
        validate_manifest_structure(manifest, expected_source_binding=stale)


def test_wrong_manifest_hash_is_rejected(generated):
    manifest, _ = generated
    broken = deepcopy(manifest)
    broken["manifest_config_sha256"] = "0" * 64
    with pytest.raises(DemoScenarioError, match="config hash"):
        validate_manifest_structure(broken)


def test_duplicate_scenario_id_is_rejected(generated):
    manifest, _ = generated
    broken = deepcopy(manifest)
    broken["scenarios"][1]["scenario_id"] = "normal_context"
    _rehash(broken)
    with pytest.raises(DemoScenarioError):
        validate_manifest_structure(broken)


def test_duplicate_target_is_rejected(generated):
    manifest, _ = generated
    broken = deepcopy(manifest)
    first = broken["scenarios"][0]
    second = broken["scenarios"][1]
    for field in ("participant_id", "public_recording_id", "event_number"):
        second[field] = first[field]
    _rehash(broken)
    with pytest.raises(DemoScenarioError, match="Duplicate demo hedefi"):
        validate_manifest_structure(broken)


def test_private_recording_id_label_and_timestamp_are_rejected(generated):
    manifest, _ = generated
    private = deepcopy(manifest)
    private["scenarios"][0]["public_recording_id"] = "experiment-2|sub-01|ses-01"
    _rehash(private)
    with pytest.raises(DemoScenarioError, match="opak"):
        validate_manifest_structure(private)
    label = deepcopy(manifest)
    label["scenarios"][0]["true_label"] = 0
    _rehash(label)
    with pytest.raises(DemoScenarioError):
        validate_manifest_structure(label)
    timestamp = deepcopy(manifest)
    timestamp["generation_timestamp"] = "2026-01-01T00:00:00Z"
    _rehash(timestamp)
    with pytest.raises(DemoScenarioError):
        validate_manifest_structure(timestamp)


def test_absolute_path_is_rejected(generated):
    manifest, _ = generated
    broken = deepcopy(manifest)
    broken["source_binding"]["offline_replay_run_signature"] = r"C:\\Users\\name"
    _rehash(broken)
    with pytest.raises(DemoScenarioError, match="mutlak yol"):
        validate_manifest_structure(broken)


def test_visibility_filters_analysis_only_without_metadata_leak(generated):
    manifest, _ = generated
    public = visible_scenarios(manifest, analysis_mode=False)
    analysis = visible_scenarios(manifest, analysis_mode=True)
    assert len(public) == 5 and len(analysis) == 6
    public_text = repr(public)
    assert all(row["scenario_id"] != "analysis_prediction_limit" for row in public)
    assert "analysis_prediction_limit" not in public_text
    assert "Analiz: tahmin sınırlılığı örneği" not in public_text
    assert all("expected_prediction_match" not in row for row in public)


def test_stale_analysis_session_and_direct_access_fail_closed(generated):
    manifest, _ = generated
    assert normalize_scenario_selection(
        manifest, "analysis_prediction_limit", analysis_mode=False
    ) == FREE_SELECTION_ID
    assert normalize_scenario_selection(
        manifest, "analysis_prediction_limit", analysis_mode=True
    ) == "analysis_prediction_limit"
    with pytest.raises(DemoScenarioError, match="kapalı"):
        scenario_by_id(
            manifest, "analysis_prediction_limit", analysis_mode=False
        )


def test_public_view_model_contains_no_label_or_scenario_metadata(catalog: FakeCatalog):
    recording = catalog._rows[0][1]
    view = build_event_view_model(
        ReplayController(recording, cursor_index=7).snapshot(),
        analysis_mode=False,
        theme=THEME,
    )
    assert "analysis" not in view
    text = repr(view)
    assert "true_label" not in text
    assert "expected_prediction_match" not in text
    assert "analysis_prediction_limit" not in text


def test_scenario_resolution_stops_playback_seeks_and_preserves_prediction(
    catalog: FakeCatalog, generated
):
    manifest, _ = generated
    row = scenario_by_id(manifest, "model_disagreement", analysis_mode=False)
    resolved = resolve_scenario_target(catalog, row, analysis_mode=False)
    expected_prediction = int(
        resolved.recording.events[resolved.cursor_index].data["instantaneous_lr_prediction"]
    )
    controller = ReplayController(resolved.recording, cursor_index=0, playing=True)
    apply_resolved_scenario(controller, resolved)
    assert controller.playing is False
    assert controller.cursor_index == row["event_number"] - 1
    assert int(controller.snapshot().event["instantaneous_lr_prediction"]) == expected_prediction
    chart = build_chart_model(
        controller.recording,
        controller.cursor_index,
        analysis_mode=False,
        history_seconds=180.0,
    )
    assert len(chart["series"]) == row["event_number"]
    assert chart["series"]["time_seconds"].max() == row["recording_relative_seconds"]


def test_analysis_target_requires_analysis_mode(catalog: FakeCatalog, generated):
    manifest, _ = generated
    row = next(row for row in manifest["scenarios"] if row["analysis_required"])
    with pytest.raises(DemoScenarioError, match="kapalı"):
        resolve_scenario_target(catalog, row, analysis_mode=False)
    resolved = resolve_scenario_target(catalog, row, analysis_mode=True)
    assert resolved.cursor_index == row["event_number"] - 1


def test_banner_is_neutral_and_not_a_success_claim():
    assert "model performansı" in SCENARIO_BANNER_DISCLAIMER
    assert "değildir" in SCENARIO_BANNER_DISCLAIMER
    assert "başarılı model" not in SCENARIO_BANNER_DISCLAIMER.casefold()


def test_plan_is_write_free(catalog: FakeCatalog, tmp_path: Path):
    result = plan_demo_scenarios(catalog, SOURCE_BINDING)
    assert result["status"] == "PLAN_VALID"
    assert result["scientific_output_write_count"] == 0
    assert list(tmp_path.iterdir()) == []


def test_atomic_build_verify_and_second_build_are_idempotent(
    catalog: FakeCatalog, tmp_path: Path
):
    target = tmp_path / "replay_demo_scenarios.yaml"
    first = build_demo_manifest_file(
        target, catalog=catalog, source_binding=SOURCE_BINDING
    )
    before = (first["manifest_sha256"], target.stat().st_mtime_ns)
    second = build_demo_manifest_file(
        target, catalog=catalog, source_binding=SOURCE_BINDING
    )
    verified = verify_demo_manifest_file(
        target, catalog=catalog, source_binding=SOURCE_BINDING
    )
    assert first["status"] == "DEMO_SCENARIOS_BUILT"
    assert second["status"] == "VERIFIED_EXISTS"
    assert verified["status"] == "DEMO_SCENARIOS_VERIFIED"
    assert (second["manifest_sha256"], target.stat().st_mtime_ns) == before
    assert verified["write_count"] == 0
    assert not target.with_name(target.name + ".tmp").exists()


def test_atomic_write_failure_creates_no_final_or_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "manifest.yaml"
    original_replace = demo.os.replace

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(demo.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        atomic_write_manifest(target, b"schema_version: 1\n")
    monkeypatch.setattr(demo.os, "replace", original_replace)
    assert not target.exists()
    assert not target.with_name(target.name + ".tmp").exists()


def _load_cli_module() -> ModuleType:
    path = Path("scripts/20_prepare_replay_demo_scenarios.py")
    spec = importlib.util.spec_from_file_location("replay_demo_cli", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_plan_build_verify_and_confirm_guard(catalog: FakeCatalog, tmp_path: Path):
    cli = _load_cli_module()
    target = tmp_path / "demo.yaml"
    plan = cli.run_action(
        "plan", manifest_path=str(target), catalog=catalog,
        source_binding=SOURCE_BINDING,
    )
    assert plan["status"] == "PLAN_VALID" and not target.exists()
    with pytest.raises(DemoScenarioError, match="confirm"):
        cli.run_action(
            "build", manifest_path=str(target), catalog=catalog,
            source_binding=SOURCE_BINDING, confirm=False,
        )
    built = cli.run_action(
        "build", manifest_path=str(target), catalog=catalog,
        source_binding=SOURCE_BINDING, confirm=True,
    )
    verified = cli.run_action(
        "verify", manifest_path=str(target), catalog=catalog,
        source_binding=SOURCE_BINDING,
    )
    assert built["status"] == "DEMO_SCENARIOS_BUILT"
    assert verified["status"] == "DEMO_SCENARIOS_VERIFIED"
