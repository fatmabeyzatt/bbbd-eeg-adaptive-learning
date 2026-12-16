from __future__ import annotations

import json
from pathlib import Path
import shutil

import pandas as pd
import pytest

from bbbd_eeg.demo_bundle import (
    COLUMNS,
    DemoBundleError,
    build_bundle_payloads,
    demo_source_binding,
    load_demo_table,
    select_participants,
    verify_demo_bundle,
)
from bbbd_eeg.offline_replay import _public_recording_id
from bbbd_eeg.replay_demo import PUBLIC_RECORDING_RE, load_demo_manifest
from bbbd_eeg.replay_ui import load_demo_catalog

BUNDLE = Path("demo_data")
ONLINE_BANNER = (
    "Örnek alt küme ile çalışan çevrim içi demo; önceden hesaplanmış tahminlerin "
    "offline oynatımı, canlı EEG değildir."
)


def _copy_bundle(tmp_path: Path) -> Path:
    target = tmp_path / "demo_data"
    shutil.copytree(BUNDLE, target)
    return target


def test_committed_bundle_verifies_without_full_outputs():
    result = verify_demo_bundle(BUNDLE)
    assert result["bundle_status"] == "DEMO_BUNDLE_VERIFIED"
    assert result["participants"] == ["exp2_sub-01", "exp2_sub-02", "exp3_sub-01", "exp3_sub-02"]
    assert result["participant_count"] == 4
    assert result["recording_count"] == 40
    assert result["window_count"] == 5538
    assert result["table_size_bytes"] < 3 * 1024 * 1024


def test_bundle_has_only_ui_fields_and_opaque_recording_ids():
    table, manifest = load_demo_table(BUNDLE)
    assert list(table.columns) == COLUMNS
    assert table["recording_id"].map(lambda value: bool(PUBLIC_RECORDING_RE.match(value))).all()
    text = (BUNDLE / "replay_subset.csv").read_text(encoding="utf-8")
    for forbidden in ("ses-0", "experiment-2|", "experiment-3|", "session", "task-stim"):
        assert forbidden not in text
    assert manifest["subset_rule"]["performance_based_selection"] is False
    assert manifest["model_fit_count"] == 0
    assert set(manifest["source_sha256"]) >= {"temporal_predictions", "uncertainty_predictions"}


def test_bundle_binding_matches_frozen_scientific_sources():
    _, manifest = load_demo_table(BUNDLE)
    binding = demo_source_binding(manifest)
    assert binding["offline_replay_run_signature"].startswith("ee7cf9a5")
    tampered = json.loads(json.dumps(manifest))
    tampered["source_binding"]["offline_replay_run_signature"] = "0" * 64
    with pytest.raises(DemoBundleError):
        demo_source_binding(tampered)


def test_table_tampering_is_detected(tmp_path):
    target = _copy_bundle(tmp_path)
    table = target / "replay_subset.csv"
    payload = table.read_bytes().replace(b",WATCH,", b",NORMAL,", 1)
    table.write_bytes(payload)
    with pytest.raises(DemoBundleError, match="SHA-256"):
        verify_demo_bundle(target)


def test_manifest_tampering_is_detected(tmp_path):
    target = _copy_bundle(tmp_path)
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["counts"]["window_count"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DemoBundleError, match="hash"):
        verify_demo_bundle(target)


def test_missing_bundle_fails_closed(tmp_path):
    with pytest.raises(DemoBundleError):
        verify_demo_bundle(tmp_path / "yok")


def test_public_recording_id_is_idempotent():
    canonical = "experiment-2|sub-01|task-stim01|ses-02"
    public = _public_recording_id(canonical)
    assert PUBLIC_RECORDING_RE.match(public)
    assert _public_recording_id(public) == public


def test_participant_rule_is_fold_ordered_not_performance_based():
    table = pd.DataFrame({
        "experiment_id": [2, 2, 2, 3, 3, 3],
        "participant_id": ["exp2_c", "exp2_a", "exp2_b", "exp3_z", "exp3_y", "exp3_x"],
        "outer_fold": [2, 0, 1, 30, 31, 32],
    })
    assert select_participants(table, []) == ["exp2_a", "exp2_b", "exp3_y", "exp3_z"]
    assert select_participants(table, ["exp3_x"]) == ["exp2_a", "exp2_b", "exp3_x", "exp3_y", "exp3_z"]
    with pytest.raises(DemoBundleError):
        select_participants(table, ["exp2_missing"])


def test_bundle_payloads_are_deterministic():
    table, manifest = load_demo_table(BUNDLE)
    kwargs = dict(
        source_binding=manifest["source_binding"],
        source_sha256=manifest["source_sha256"],
        scenario_manifest_path="configs/replay_demo_scenarios.yaml",
    )
    first = build_bundle_payloads(table, **kwargs)
    assert first == build_bundle_payloads(table, **kwargs)
    assert first[0] == (BUNDLE / "replay_subset.csv").read_bytes()
    assert first[1] == (BUNDLE / "manifest.json").read_bytes()


def test_demo_scenarios_validate_on_bundle():
    catalog = load_demo_catalog(BUNDLE)
    assert catalog.data_mode == "demo"
    manifest, _ = load_demo_manifest(
        "configs/replay_demo_scenarios.yaml",
        catalog=catalog,
        source_binding=demo_source_binding(catalog.source_manifest),
        require_reproducible=True,
    )
    assert len(manifest["scenarios"]) == 6


def test_public_event_view_hides_ground_truth():
    catalog = load_demo_catalog(BUNDLE)
    option = catalog.recording_options(catalog.participants()[0])[0]
    event = catalog.recording(option.canonical_id).events[0]
    public = event.as_dict()
    assert "true_label" not in public and "true_label_name" not in public
    assert "true_label" in event.as_dict(analysis_mode=True)


def _demo_app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("BBBD_REPLAY_DATA", "demo")
    return AppTest.from_file("app/offline_replay_app.py", default_timeout=60).run(timeout=60)


def _public_text(test) -> str:
    return " ".join(
        str(getattr(element, "value", ""))
        for name in ("markdown", "caption", "warning", "info", "success", "metric", "error")
        for element in getattr(test, name)
    )


def test_streamlit_demo_mode_renders_banner_without_labels(monkeypatch):
    test = _demo_app(monkeypatch)
    assert not list(test.exception)
    assert not list(test.error)
    text = _public_text(test)
    assert ONLINE_BANNER in text
    assert "CANLI EEG DEĞİL" in text
    assert "CC BY 4.0" in text
    assert test.toggle[0].value is False
    assert not any(metric.label == "Gerçek kayıt etiketi" for metric in test.metric)
    options = test.selectbox[0].options
    assert "Süreklilik gösteren dikkat azalması" in options
    assert "Analiz: tahmin sınırlılığı örneği" not in options
    assert "ses-0" not in text


def test_streamlit_demo_mode_scenario_selection(monkeypatch):
    test = _demo_app(monkeypatch)
    test.selectbox[0].select("Süreklilik gösteren dikkat azalması").run(timeout=60)
    assert not list(test.exception)
    assert not any(metric.label == "Gerçek kayıt etiketi" for metric in test.metric)


def test_streamlit_demo_mode_analysis_toggle_shows_label_only_on_request(monkeypatch):
    test = _demo_app(monkeypatch)
    test.toggle[0].set_value(True).run(timeout=60)
    assert not list(test.exception)
    assert any(metric.label == "Gerçek kayıt etiketi" for metric in test.metric)


def test_cloud_entrypoint_and_requirements():
    entry = Path("app/streamlit_app.py").read_text(encoding="utf-8")
    assert "from offline_replay_app import main" in entry
    requirements = Path("app/requirements.txt").read_text(encoding="utf-8")
    for package in ("streamlit==", "pandas==", "scikit-learn==", "PyYAML==", "psutil=="):
        assert package in requirements
    assert "mne" not in requirements.lower()
    config = Path(".streamlit/config.toml").read_text(encoding="utf-8")
    assert "address" not in config


@pytest.mark.requires_outputs(
    "outputs/checkpoints/full_temporal_complete.json",
    "outputs/checkpoints/uncertainty_audit_complete.json",
    "outputs/checkpoints/full_calibration_complete.json",
)
def test_bundle_reproduces_from_full_verified_sources():
    from bbbd_eeg.demo_bundle import verify_demo_bundle_against_sources

    result = verify_demo_bundle_against_sources("configs/default.yaml", bundle_dir=BUNDLE)
    assert result["status"] == "DEMO_BUNDLE_REPRODUCED"


@pytest.mark.requires_outputs(
    "outputs/checkpoints/full_temporal_complete.json",
    "outputs/checkpoints/uncertainty_audit_complete.json",
    "outputs/checkpoints/full_calibration_complete.json",
)
def test_bundle_events_equal_full_replay_events():
    from bbbd_eeg.replay_ui import load_verified_catalog

    demo = load_demo_catalog(BUNDLE)
    full = load_verified_catalog("configs/default.yaml")
    for participant in demo.participants():
        full_ids = {o.public_id: o.canonical_id for o in full.recording_options(participant)}
        for option in demo.recording_options(participant):
            demo_events = [e.as_dict() for e in demo.recording(option.canonical_id).events]
            full_events = [e.as_dict() for e in full.recording(full_ids[option.public_id]).events]
            assert demo_events == full_events
