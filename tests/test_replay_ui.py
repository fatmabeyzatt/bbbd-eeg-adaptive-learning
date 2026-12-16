from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tomllib

import pytest

from bbbd_eeg.config import load_config
from bbbd_eeg.offline_replay import ReplayEvent, ReplayRecording, offline_replay_config_sha256
from bbbd_eeg.replay_ui import (
    EXPECTED_REPLAY_CONFIG_SHA256,
    ReplayController,
    STATE_PRESENTATION,
    build_chart_model,
    build_event_view_model,
    create_probability_figure,
    find_sustained_manual_target,
    load_verified_catalog,
    load_replay_ui_config,
    playback_interval_seconds,
    source_cache_identity,
    validate_replay_ui_config,
)


def _event(
    state: str,
    index: int,
    *,
    recording_id: str = "experiment-2|sub-01|task-stim01|ses-02",
    disagreement: bool = False,
) -> ReplayEvent:
    probabilities = [0.20, 0.48, 0.79, 0.44]
    probability = probabilities[index]
    votes = (int(probability >= 0.5), 0, 1)
    return ReplayEvent({
        "experiment_id": 2,
        "participant_id": "exp2_sub-01",
        "outer_fold": 0,
        "recording_id": recording_id,
        "window_id": f"window-{index}",
        "start_sample": index * 256,
        "start_seconds": index * 2.0,
        "window_duration_seconds": 4.0,
        "stride_seconds": 2.0,
        "calibrated_lr_probability": probability,
        "instantaneous_lr_prediction": int(probability >= 0.5),
        "selected_temporal_config_id": "T00",
        "temporal_alpha": 0.2,
        "temporal_threshold": 0.55,
        "temporal_consecutive": 3,
        "temporal_policy": "NONE",
        "smoothed_probability": min(1.0, probability + 0.02),
        "temporal_state": state,
        "temporal_alarm_active": state == "SUSTAINED_DISTRACTION",
        "disagreement_suppressed": False,
        "lr_normalized_entropy": 0.4,
        "lr_margin_uncertainty": 0.3,
        "calibrated_svm_probability": max(0.0, probability - 0.04),
        "calibrated_rf_probability": min(1.0, probability + 0.03),
        "lr_vote": votes[0],
        "svm_vote": votes[1],
        "rf_vote": votes[2],
        "vote_pattern": "".join(str(value) for value in votes),
        "model_disagreement": disagreement,
        "true_label": 1,
        "true_label_name": "distracted_dual_task",
        "presentation_state": "SUSTAINED_DISTRACTION" if state == "SUSTAINED_DISTRACTION" else "ATTENTIVE",
        "status_message": "test",
        "disagreement_message": None,
        "learning_guidance": (
            "Kısa bir ara vermeyi veya son bölümü yeniden gözden geçirmeyi düşünebilirsin."
            if state == "SUSTAINED_DISTRACTION" else None
        ),
    })


def _recording() -> ReplayRecording:
    states = ("NORMAL", "WATCH", "SUSTAINED_DISTRACTION", "RECOVERY")
    return ReplayRecording(
        participant_id="exp2_sub-01",
        outer_fold=0,
        recording_id="experiment-2|sub-01|task-stim01|ses-02",
        events=tuple(_event(state, index) for index, state in enumerate(states)),
    )


def _settings() -> dict:
    return load_replay_ui_config()


def test_replay_ui_config_is_local_safe_and_does_not_change_scientific_hash():
    before = offline_replay_config_sha256(load_config()["offline_replay"])
    settings = _settings()
    after = offline_replay_config_sha256(load_config()["offline_replay"])
    assert settings["analysis_mode_default"] is False
    assert settings["host"] == "127.0.0.1"
    assert before == after == EXPECTED_REPLAY_CONFIG_SHA256


def test_streamlit_theme_uses_accessible_blue_without_changing_scientific_config():
    before = offline_replay_config_sha256(load_config()["offline_replay"])
    theme = tomllib.loads(Path(".streamlit/config.toml").read_text(encoding="utf-8"))
    after = offline_replay_config_sha256(load_config()["offline_replay"])
    assert theme["theme"]["primaryColor"] == "#2563EB"
    assert theme["browser"]["gatherUsageStats"] is False
    assert before == after == EXPECTED_REPLAY_CONFIG_SHA256


@pytest.mark.parametrize("speed", [0.25, 3.0, 20.0])
def test_invalid_playback_speed_is_rejected(speed: float):
    settings = deepcopy(_settings())
    settings["allowed_playback_speeds"] = [0.5, 1.0, speed, 5.0, 10.0]
    with pytest.raises(ValueError, match="playback speed"):
        validate_replay_ui_config(settings)
    with pytest.raises(ValueError, match="playback speed"):
        playback_interval_seconds(speed)


@pytest.mark.parametrize("port", [80, 0, 65536, "8501", True])
def test_invalid_port_is_rejected(port):
    settings = deepcopy(_settings())
    settings["port"] = port
    with pytest.raises(ValueError, match="port"):
        validate_replay_ui_config(settings)


@pytest.mark.parametrize(
    ("state", "label", "theme_key"),
    [
        ("NORMAL", "Dikkat göstergeleri dengeli", "normal"),
        ("WATCH", "Olası dikkat azalması izleniyor", "watch"),
        (
            "SUSTAINED_DISTRACTION",
            "Süreklilik gösteren dikkat azalması olabilir",
            "sustained_distraction",
        ),
        ("RECOVERY", "Dikkat göstergeleri yeniden dengeleniyor", "recovery"),
    ],
)
def test_authoritative_state_text_color_and_guidance(state: str, label: str, theme_key: str):
    recording = _recording()
    index = [event.data["temporal_state"] for event in recording.events].index(state)
    controller = ReplayController(recording, cursor_index=index)
    model = build_event_view_model(
        controller.snapshot(), analysis_mode=False, theme=_settings()["theme"]
    )
    assert model["state"]["code"] == state
    assert model["state"]["label"] == label
    assert model["state"]["color"] == _settings()["theme"][theme_key]
    assert (model["guidance"]["message"] is not None) == (
        state == "SUSTAINED_DISTRACTION"
    )


def test_unknown_temporal_state_is_rejected():
    recording = ReplayRecording("p", 0, "r", (_event("UNKNOWN", 0, recording_id="r"),))
    controller = ReplayController(recording)
    with pytest.raises(ValueError, match="Bilinmeyen authoritative"):
        build_event_view_model(
            controller.snapshot(), analysis_mode=False, theme=_settings()["theme"]
        )


def test_replay_controls_bounds_seek_and_autoplay_end():
    controller = ReplayController(_recording())
    assert controller.snapshot().cursor_index == 0
    assert controller.next().cursor_index == 1
    assert controller.previous().cursor_index == 0
    assert controller.seek(2).cursor_index == 2
    assert controller.end().cursor_index == 3 and controller.playing is False
    assert controller.next().cursor_index == 3
    assert controller.reset().cursor_index == 0
    controller.play()
    controller.autoplay_step()
    controller.autoplay_step()
    final = controller.autoplay_step()
    assert final.cursor_index == 3
    assert controller.playing is False
    with pytest.raises(ValueError, match="sınırları dışında"):
        controller.seek(4)


def test_participant_or_recording_change_resets_cursor_playback_and_analysis():
    first = _recording()
    second = ReplayRecording(
        "exp3_sub-01", 30, "experiment-3|sub-01|task-stim01|ses-01",
        tuple(_event(state, index, recording_id="experiment-3|sub-01|task-stim01|ses-01")
              for index, state in enumerate(("NORMAL", "WATCH", "RECOVERY", "NORMAL"))),
    )
    controller = ReplayController(first, analysis_mode=True, cursor_index=2, playing=True)
    snapshot = controller.replace_recording(second)
    assert snapshot.cursor_index == 0
    assert controller.playing is False
    assert controller.analysis_mode is False
    assert controller.recording.participant_id == "exp3_sub-01"


@pytest.mark.parametrize(
    ("speed", "interval"), [(0.5, 4.0), (1.0, 2.0), (2.0, 1.0), (5.0, 0.4), (10.0, 0.2)]
)
def test_playback_speed_interval(speed: float, interval: float):
    assert playback_interval_seconds(speed) == pytest.approx(interval)


def test_public_view_chart_and_recording_identity_are_label_safe():
    controller = ReplayController(_recording(), cursor_index=2)
    public = build_event_view_model(
        controller.snapshot(), analysis_mode=False, theme=_settings()["theme"]
    )
    serialized = repr(public)
    assert "true_label" not in serialized
    assert "true_label_name" not in serialized
    assert "distracted_dual_task" not in serialized
    assert "ses-02" not in public["identity"]["recording_id"]
    assert public["identity"]["recording_id"].startswith("replay-recording-")
    chart = build_chart_model(
        controller.recording, controller.cursor_index,
        analysis_mode=False, history_seconds=180.0,
    )
    assert "ground_truth" not in chart["series"].columns
    assert chart["y_range"] == (0.0, 1.0)
    assert chart["cursor_time"] == 4.0
    assert {
        "lr_probability", "smoothed_probability", "instantaneous_threshold",
        "temporal_threshold",
    }.issubset(chart["series"].columns)
    assert chart["series"]["instantaneous_threshold"].eq(0.5).all()
    figure = create_probability_figure(chart)
    assert figure.axes[0].get_ylim() == pytest.approx((0.0, 1.0))


def test_first_event_chart_uses_full_recording_axis_marker_and_no_future_probabilities():
    recording = _recording()
    chart = build_chart_model(
        recording, 0, analysis_mode=False, history_seconds=180.0
    )
    assert chart["series"]["time_seconds"].tolist() == [0.0]
    assert chart["recording_end_time"] == 6.0
    figure = create_probability_figure(chart)
    axis = figure.axes[0]
    assert axis.get_xlim()[0] == pytest.approx(0.0)
    assert axis.get_xlim()[1] >= chart["recording_end_time"]
    assert axis.get_ylim() == pytest.approx((0.0, 1.0))
    lr_line = next(line for line in axis.lines if line.get_label() == "Kalibre LR olasılığı")
    smoothed_line = next(
        line for line in axis.lines if line.get_label() == "Zamansal yumuşatılmış olasılık"
    )
    current_line = next(line for line in axis.lines if line.get_label() == "Mevcut zaman")
    assert lr_line.get_marker() == "o" and smoothed_line.get_marker() == "o"
    assert list(lr_line.get_xdata()) == [0.0]
    assert list(smoothed_line.get_xdata()) == [0.0]
    assert set(float(value) for value in current_line.get_xdata()) == {0.0}


def test_single_event_chart_has_non_singular_safe_time_axis():
    event = _event("NORMAL", 0, recording_id="single-recording")
    recording = ReplayRecording("p", 0, "single-recording", (event,))
    chart = build_chart_model(
        recording, 0, analysis_mode=False, history_seconds=180.0
    )
    figure = create_probability_figure(chart)
    assert figure.axes[0].get_xlim()[0] == pytest.approx(0.0)
    assert figure.axes[0].get_xlim()[1] >= chart["recording_end_time"]
    assert figure.axes[0].get_xlim()[1] > 0.0


def test_analysis_mode_reveals_label_without_changing_prediction_state_or_guidance():
    controller = ReplayController(_recording(), cursor_index=2)
    public = build_event_view_model(
        controller.snapshot(), analysis_mode=False, theme=_settings()["theme"]
    )
    controller.set_analysis_mode(True)
    analysis = build_event_view_model(
        controller.snapshot(), analysis_mode=True, theme=_settings()["theme"]
    )
    assert analysis["analysis"]["true_label"] == 1
    assert analysis["analysis"]["true_label_name"] == "distracted_dual_task"
    assert analysis["analysis"]["display_label"] == "Dikkati dağılmış — ikili görev"
    assert analysis["analysis"]["description"] == (
        "Bu etiket kayıt boyunca sabittir; model girdisi veya kayıt seçimi değildir."
    )
    for section in ("state", "probabilities", "uncertainty", "guidance"):
        assert public[section] == analysis[section]
    chart = build_chart_model(
        controller.recording, controller.cursor_index,
        analysis_mode=True, history_seconds=180.0,
    )
    assert chart["series"]["ground_truth"].eq(1).all()


def test_analysis_mode_zero_label_is_explicitly_visible_without_moving_ground_truth():
    event = _event("NORMAL", 0, recording_id="attentive-recording")
    event.data["true_label"] = 0
    event.data["true_label_name"] = "attentive"
    recording = ReplayRecording("p", 0, "attentive-recording", (event,))
    controller = ReplayController(recording, analysis_mode=True)
    view = build_event_view_model(
        controller.snapshot(), analysis_mode=True, theme=_settings()["theme"]
    )
    assert view["analysis"]["display_label"] == "Dikkatli"
    chart = build_chart_model(
        recording, 0, analysis_mode=True, history_seconds=180.0
    )
    assert chart["series"]["ground_truth"].tolist() == [0]
    figure = create_probability_figure(chart)
    ground_truth = next(
        line for line in figure.axes[0].lines
        if line.get_label() == "Gerçek etiket (model tahmini değil)"
    )
    assert list(ground_truth.get_ydata()) == [0]
    assert ground_truth.get_linewidth() >= 2.0


def test_model_panel_has_three_probabilities_votes_and_does_not_override_lr_prediction():
    event = _event("WATCH", 1, disagreement=True)
    event.data["instantaneous_lr_prediction"] = 1
    event.data["lr_vote"] = 1
    event.data["svm_vote"] = 0
    event.data["rf_vote"] = 0
    recording = ReplayRecording("p", 0, "r", (event,))
    controller = ReplayController(recording, analysis_mode=True)
    view = build_event_view_model(
        controller.snapshot(), analysis_mode=True, theme=_settings()["theme"]
    )
    uncertainty = view["uncertainty"]
    assert {"calibrated_lr", "calibrated_svm", "calibrated_rf"}.issubset(uncertainty)
    assert (uncertainty["lr_vote"], uncertainty["svm_vote"], uncertainty["rf_vote"]) == (1, 0, 0)
    assert uncertainty["disagreement_message"] == "Modeller aynı tahminde birleşmiyor."
    assert view["analysis"]["instantaneous_prediction"] == 1


def test_source_cache_identity_is_stable_and_invalidates_on_source_change(tmp_path: Path):
    settings = deepcopy(load_config()["offline_replay"])
    for index, (_, (path_key, hash_key)) in enumerate(
        sorted(__import__("bbbd_eeg.offline_replay", fromlist=["SOURCE_BINDINGS"]).SOURCE_BINDINGS.items())
    ):
        source = tmp_path / f"source-{index}.dat"
        source.write_bytes(f"value-{index}".encode())
        settings[path_key] = str(source)
        settings[hash_key] = f"hash-{index}"
    config = {"offline_replay": settings}
    first = source_cache_identity(config)
    second = source_cache_identity(config)
    assert first == second
    target = Path(settings["temporal_predictions"])
    target.write_bytes(b"changed-size")
    assert source_cache_identity(config) != first


def test_view_model_mutation_does_not_affect_another_session():
    recording = _recording()
    first = build_event_view_model(
        ReplayController(recording).snapshot(), analysis_mode=False, theme=_settings()["theme"]
    )
    first["state"]["label"] = "mutated"
    second = build_event_view_model(
        ReplayController(recording).snapshot(), analysis_mode=False, theme=_settings()["theme"]
    )
    assert second["state"]["label"] == STATE_PRESENTATION["NORMAL"]["label"]


@pytest.mark.requires_outputs(
    "outputs/checkpoints/full_calibration_complete.json",
    "outputs/checkpoints/uncertainty_audit_complete.json",
    "outputs/checkpoints/full_temporal_complete.json",
)
def test_verified_catalog_has_public_sustained_manual_target():
    target = find_sustained_manual_target(
        load_verified_catalog(), theme=_settings()["theme"]
    )
    assert target["participant_id"].startswith("exp")
    assert target["public_recording_id"].startswith("replay-recording-")
    assert "ses-" not in target["public_recording_id"]
    assert target["event_number"] <= target["event_count"]
    assert target["start_seconds"] >= 0.0
    assert not ({"condition", "true_label", "true_label_name"} & target.keys())


def test_analysis_card_is_rendered_before_probability_chart():
    source = Path("app/offline_replay_app.py").read_text(encoding="utf-8")
    panel = source[source.index("def _render_replay_panel"):source.index("def render_app")]
    assert panel.index("_render_state_card(view)") < panel.index("_render_analysis(view)")
    assert panel.index("_render_analysis(view)") < panel.index("build_chart_model(")


@pytest.mark.requires_outputs(
    "outputs/checkpoints/full_calibration_complete.json",
    "outputs/checkpoints/uncertainty_audit_complete.json",
    "outputs/checkpoints/full_temporal_complete.json",
)
def test_streamlit_app_smoke_renders_without_exception():
    from streamlit.testing.v1 import AppTest

    test = AppTest.from_file(
        "app/offline_replay_app.py",
        default_timeout=60,
    ).run(timeout=60)
    assert not list(test.exception)
    assert test.title[0].value == "EEG Dikkat Durumu — Çevrimdışı Kayıt Oynatma"
    assert len(test.selectbox) >= 4
    assert test.toggle[0].value is False
    assert test.selectbox[0].label == "Demo senaryosu"
    assert "Serbest kayıt seçimi" in test.selectbox[0].options
    assert "Analiz: tahmin sınırlılığı örneği" not in test.selectbox[0].options
    assert test.selectbox[1].label == "Deney filtresi"
    assert "Tümü" in test.selectbox[1].options
    assert test.selectbox[2].label == "Katılımcı"
    assert test.selectbox[3].label == "Kayıt"
    assert not any(metric.label == "Gerçek kayıt etiketi" for metric in test.metric)
    public_text = " ".join(
        str(getattr(element, "value", ""))
        for collection_name in (
            "markdown", "caption", "warning", "info", "success", "metric"
        )
        for element in getattr(test, collection_name)
    )
    assert "ÇEVRİMDIŞI KAYIT" in public_text
    assert "CANLI EEG DEĞİL" in public_text
    assert "EEG Attention State — Offline Replay" not in public_text
    assert "distracted_dual_task" not in public_text
    assert "ses-01" not in public_text and "ses-02" not in public_text
    assert all("ses-" not in str(option) for option in test.selectbox[3].options)
    forbidden_user_text = ("All", "likelihood", "signal", "event", "vote pattern", "temporary alarm")
    assert not any(value.casefold() in public_text.casefold() for value in forbidden_user_text)
    button_labels = {button.label for button in test.button}
    assert {"↺ Baştan başlat", "← Önceki pencere", "▶ Oynat", "Sonraki pencere →", "Sona git ⇥"}.issubset(button_labels)
    play = next(button for button in test.button if button.label == "▶ Oynat")
    play.click().run(timeout=20)
    pause = next(button for button in test.button if button.label == "⏸ Duraklat")
    pause.click().run(timeout=20)
    test.selectbox[0].select("Süreklilik gösteren dikkat azalması").run(timeout=20)
    assert not list(test.exception)
    assert test.toggle[0].value is False
    assert test.selectbox[1].value == "Deney 2"
    assert test.selectbox[2].value == "exp2_sub-01"
    assert test.selectbox[3].value == "replay-recording-2ea48da8264a8aa6"
    assert any(
        metric.label == "Mevcut / toplam pencere" and metric.value == "8 / 91"
        for metric in test.metric
    )
    scenario_text = " ".join(
        str(getattr(element, "value", ""))
        for collection in (test.info, test.caption)
        for element in collection
    )
    assert "Süreklilik gösteren dikkat azalması" in scenario_text
    assert "model performansı veya genellenebilir başarı örneği değildir" in scenario_text
    test.selectbox[0].select("Serbest kayıt seçimi").run(timeout=20)
    assert test.selectbox[0].value == "free_selection"
    test.toggle[0].set_value(True).run(timeout=20)
    assert not list(test.exception)
    assert "Analiz: tahmin sınırlılığı örneği" in test.selectbox[0].options
    test.selectbox[0].select("Analiz: tahmin sınırlılığı örneği").run(timeout=20)
    assert not list(test.exception)
    assert any(metric.label == "Gerçek kayıt etiketi" for metric in test.metric)
    assert any(metric.value in {"Dikkatli", "Dikkati dağılmış — ikili görev"} for metric in test.metric)
    assert any(subheader.value == "Gerçek kayıt etiketi" for subheader in test.subheader)
    assert any(metric.label == "Sonuç" and metric.value in {"Doğru", "Yanlış"} for metric in test.metric)
    test.toggle[0].set_value(False).run(timeout=20)
    assert not list(test.exception)
    assert test.selectbox[0].value == "free_selection"
    assert "Analiz: tahmin sınırlılığı örneği" not in test.selectbox[0].options
    assert not any(metric.label == "Gerçek kayıt etiketi" for metric in test.metric)


@pytest.mark.requires_outputs(
    "outputs/checkpoints/full_calibration_complete.json",
    "outputs/checkpoints/uncertainty_audit_complete.json",
    "outputs/checkpoints/full_temporal_complete.json",
)
def test_invalid_demo_manifest_disables_only_presets_and_keeps_free_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv(
        "BBBD_REPLAY_DEMO_CONFIG", str(tmp_path / "missing-demo-manifest.yaml")
    )
    test = AppTest.from_file(
        "app/offline_replay_app.py",
        default_timeout=60,
    ).run(timeout=60)
    assert not list(test.exception)
    assert test.selectbox[0].label == "Demo senaryosu"
    assert test.selectbox[0].value == "free_selection"
    assert test.selectbox[0].options == ["Serbest kayıt seçimi"]
    assert test.selectbox[0].disabled is True
    assert any(
        warning.value
        == "Demo senaryoları doğrulanamadı; serbest kayıt seçimi kullanılabilir."
        for warning in test.warning
    )
    assert test.selectbox[1].label == "Deney filtresi"
    assert test.selectbox[1].disabled is False
