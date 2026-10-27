"""Streamlit page for deterministic, read-only offline attention replay."""

from __future__ import annotations

import os
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from bbbd_eeg.config import load_config
from bbbd_eeg.replay_ui import (
    ANALYSIS_WARNING,
    CONSTANT_LABEL_WARNING,
    DISCLAIMER,
    ReplayCatalog,
    ReplayController,
    build_chart_model,
    build_event_view_model,
    create_probability_figure,
    load_replay_ui_config,
    load_verified_catalog,
    playback_interval_seconds,
    source_cache_identity,
)


@st.cache_resource(
    show_spinner=(
        "Doğrulanmış replay kayıtları yükleniyor… "
        "İlk açılış yaklaşık 20 saniye sürebilir."
    )
)
def _catalog_for_identity(
    config_path: str,
    cache_identity: tuple[Any, ...],
) -> ReplayCatalog:
    """Cache only the immutable catalog; cursor state remains browser-session local."""
    config = load_config(config_path)
    if source_cache_identity(config) != cache_identity:
        raise RuntimeError("Replay source identity yükleme öncesinde değişti.")
    return load_verified_catalog(config_path)


def _load_catalog(config_path: str) -> ReplayCatalog:
    config = load_config(config_path)
    return _catalog_for_identity(config_path, source_cache_identity(config))


def _render_identity_banner(page_title: str) -> None:
    st.title(page_title)
    st.caption("Önceden kaydedilmiş ve doğrulanmış tahminlerin zaman sıralı yeniden oynatımı.")
    st.markdown(
        """
        <div style="display:flex;gap:.55rem;margin:.35rem 0 .75rem 0;flex-wrap:wrap">
          <span style="background:#2563EB;color:white;padding:.28rem .65rem;border-radius:.45rem;font-weight:700">ÇEVRİMDIŞI KAYIT</span>
          <span style="background:#C2410C;color:white;padding:.28rem .65rem;border-radius:.45rem;font-weight:700">CANLI EEG DEĞİL</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(DISCLAIMER, icon="⚠️")


def _ensure_controller(
    catalog: ReplayCatalog,
    participant_id: str,
    canonical_recording_id: str,
) -> ReplayController:
    selection = (participant_id, canonical_recording_id)
    previous = st.session_state.get("replay_selection")
    if previous != selection or "replay_controller" not in st.session_state:
        controller = ReplayController(catalog.recording(canonical_recording_id))
        st.session_state["replay_controller"] = controller
        st.session_state["replay_selection"] = selection
        st.session_state["analysis_mode_toggle"] = False
        st.session_state["timeline_slider"] = 0
        st.session_state["autoplay_last_tick"] = time.monotonic()
    return st.session_state["replay_controller"]


def _render_sidebar(
    catalog: ReplayCatalog,
    settings: dict[str, Any],
) -> tuple[ReplayController, float]:
    with st.sidebar:
        st.header("Kayıt oynatma")
        experiment_label = st.selectbox(
            "Deney filtresi",
            ["Tümü", "Deney 2", "Deney 3"],
            key="experiment_filter",
        )
        experiment = {"Tümü": None, "Deney 2": 2, "Deney 3": 3}[experiment_label]
        participants = catalog.participants(experiment)
        participant = st.selectbox("Katılımcı", participants, key="participant_select")
        options = catalog.recording_options(participant)
        public_ids = [option.public_id for option in options]
        selected_public_id = st.selectbox(
            "Kayıt", public_ids, key="recording_select"
        )
        canonical_id = next(
            option.canonical_id for option in options if option.public_id == selected_public_id
        )
        controller = _ensure_controller(catalog, participant, canonical_id)
        speed = float(
            st.select_slider(
                "Oynatma hızı",
                options=[float(value) for value in settings["allowed_playback_speeds"]],
                value=float(settings["default_playback_speed"]),
                format_func=lambda value: f"{value:g}×",
                key="playback_speed",
            )
        )
        analysis_mode = st.toggle(
            "Analiz modu — gerçek etiketi göster",
            value=False,
            key="analysis_mode_toggle",
        )
        controller.set_analysis_mode(analysis_mode)
        if analysis_mode:
            st.warning(ANALYSIS_WARNING)
        st.caption("Kayıtlar gizliliği koruyan opak kimliklerle gösterilir.")
    return controller, speed


def _render_state_card(view: dict[str, Any]) -> None:
    state = view["state"]
    st.markdown(
        f"""
        <div style="border-left:.6rem solid {state['color']};background:#F7F9FC;padding:1rem 1.1rem;border-radius:.55rem;margin-bottom:.65rem">
          <div style="font-size:1.3rem;font-weight:750;color:#172B4D">{state['icon']} {state['label']}</div>
          <div style="font-size:.78rem;color:#52616B;margin-top:.22rem">Teknik durum: {state['code']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    probabilities = view["probabilities"]
    primary = st.columns(3)
    primary[0].metric("Dikkat dağınıklığı olasılığı", f"{probabilities['calibrated_lr']:.3f}")
    primary[1].metric("Zamansal yumuşatılmış olasılık", f"{probabilities['smoothed']:.3f}")
    primary[2].metric("Temporal eşik", f"{probabilities['temporal_threshold']:.2f}")
    secondary = st.columns(2)
    secondary[0].metric("Temporal alarm", "AKTİF" if state["alarm_active"] else "PASİF")
    secondary[1].metric(
        "Model uyuşmazlığı",
        "VAR" if view["uncertainty"]["model_disagreement"] else "YOK",
    )


def _render_uncertainty(view: dict[str, Any]) -> None:
    uncertainty = view["uncertainty"]
    with st.expander("Belirsizlik ve model uyuşması", expanded=True):
        first = st.columns(3)
        first[0].metric("LR normalize entropisi", f"{uncertainty['lr_normalized_entropy']:.3f}")
        first[1].metric("LR marj belirsizliği", f"{uncertainty['lr_margin_uncertainty']:.3f}")
        first[2].metric("LR olasılığı", f"{uncertainty['calibrated_lr']:.3f}")
        probabilities = st.columns(2)
        probabilities[0].metric("SVM olasılığı", f"{uncertainty['calibrated_svm']:.3f}")
        probabilities[1].metric("RF olasılığı", f"{uncertainty['calibrated_rf']:.3f}")
        second = st.columns(4)
        second[0].metric("LR oyu", str(uncertainty["lr_vote"]))
        second[1].metric("SVM oyu", str(uncertainty["svm_vote"]))
        second[2].metric("RF oyu", str(uncertainty["rf_vote"]))
        second[3].metric("Oy deseni", uncertainty["vote_pattern"])
        if uncertainty["model_disagreement"]:
            st.warning(uncertainty["disagreement_message"])
        else:
            st.info(uncertainty["disagreement_message"])
        st.caption(
            "Bu göstergeler yalnız açıklayıcıdır; yeni alarm eşiği veya çoğunluk oyu kararı üretmez."
        )


def _render_analysis(view: dict[str, Any]) -> None:
    analysis = view.get("analysis")
    if analysis is None:
        return
    st.warning(CONSTANT_LABEL_WARNING)
    st.subheader("Gerçek kayıt etiketi")
    columns = st.columns(3)
    columns[0].metric("Gerçek kayıt etiketi", analysis["display_label"])
    columns[1].metric("Anlık tahmin", analysis["instantaneous_prediction_label"])
    columns[2].metric("Sonuç", "Doğru" if analysis["prediction_correct"] else "Yanlış")
    st.caption(analysis["description"])


def _render_replay_panel(
    controller: ReplayController,
    speed: float,
    settings: dict[str, Any],
) -> None:
    interval = playback_interval_seconds(speed)

    @st.fragment(run_every=interval if controller.playing else None)
    def replay_fragment() -> None:
        active: ReplayController = st.session_state["replay_controller"]
        if active.playing:
            now = time.monotonic()
            last_tick = float(st.session_state.get("autoplay_last_tick", now))
            if now - last_tick >= interval * 0.85:
                active.autoplay_step()
                st.session_state["timeline_slider"] = active.cursor_index
                st.session_state["autoplay_last_tick"] = now
                if not active.playing:
                    st.rerun(scope="app")

        primary_controls = st.columns(3)
        if primary_controls[0].button("↺ Baştan başlat", width="stretch"):
            active.reset()
            st.session_state["timeline_slider"] = active.cursor_index
        if primary_controls[1].button("← Önceki pencere", width="stretch"):
            active.previous()
            st.session_state["timeline_slider"] = active.cursor_index
        play_label = "⏸ Duraklat" if active.playing else "▶ Oynat"
        play_type = "secondary" if active.playing else "primary"
        if primary_controls[2].button(
            play_label, width="stretch", type=play_type
        ):
            if active.playing:
                active.pause()
            else:
                active.play()
                st.session_state["autoplay_last_tick"] = time.monotonic()
            st.rerun(scope="app")
        navigation_controls = st.columns(2)
        if navigation_controls[0].button("Sonraki pencere →", width="stretch"):
            active.next()
            st.session_state["timeline_slider"] = active.cursor_index
        if navigation_controls[1].button("Sona git ⇥", width="stretch"):
            active.end()
            st.session_state["timeline_slider"] = active.cursor_index

        st.session_state.setdefault("timeline_slider", active.cursor_index)
        slider_value = st.slider(
            "Kayıt zamanı / pencere",
            min_value=0,
            max_value=active.event_count - 1,
            key="timeline_slider",
        )
        if int(slider_value) != active.cursor_index:
            active.seek(int(slider_value))

        snapshot = active.snapshot()
        view = build_event_view_model(
            snapshot,
            analysis_mode=active.analysis_mode,
            theme=settings["theme"],
        )
        progress = view["progress"]
        st.progress(progress["event_number"] / progress["event_count"])
        info = st.columns(4)
        info[0].metric("Mevcut / toplam pencere", f"{progress['event_number']} / {progress['event_count']}")
        info[1].metric("Simülasyon zamanı", f"{progress['start_seconds']:.1f} s")
        info[2].metric("Pencere adımı", f"{progress['stride_seconds']:.0f} s")
        info[3].metric("Pencere süresi", f"{progress['window_duration_seconds']:.0f} s")

        _render_state_card(view)
        _render_analysis(view)
        chart = build_chart_model(
            active.recording,
            active.cursor_index,
            analysis_mode=active.analysis_mode,
            history_seconds=float(settings["chart_history_seconds"]),
        )
        figure = create_probability_figure(chart)
        st.pyplot(figure, width="stretch")
        plt.close(figure)
        _render_uncertainty(view)
        guidance = view["guidance"]
        if guidance["message"]:
            st.success(guidance["message"], icon="💡")
            st.caption(guidance["disclaimer"])

    replay_fragment()


def render_app(catalog: ReplayCatalog, settings: dict[str, Any]) -> None:
    """Render the page from a verified catalog; safe to call from AppTest."""
    st.set_page_config(page_title=settings["page_title"], layout="wide")
    _render_identity_banner(settings["page_title"])
    controller, speed = _render_sidebar(catalog, settings)
    _render_replay_panel(controller, speed, settings)


def main() -> None:
    """Load verified sources and render; importing this module does not execute it."""
    config_path = os.environ.get("BBBD_CONFIG_PATH", "configs/default.yaml")
    ui_config_path = os.environ.get("BBBD_REPLAY_UI_CONFIG", "configs/replay_ui.yaml")
    try:
        settings = load_replay_ui_config(ui_config_path)
        catalog = _load_catalog(config_path)
    except Exception as error:  # Streamlit must fail closed without source paths in UI.
        st.set_page_config(
            page_title="Çevrimdışı Kayıt Oynatma — kaynak doğrulama hatası",
            layout="wide",
        )
        st.error("Doğrulanmış çevrimdışı kayıt kaynakları yüklenemedi. Arayüz başlatılmadı.")
        st.caption(f"Hata türü: {type(error).__name__}")
        return
    render_app(catalog, settings)


if __name__ == "__main__":
    main()
