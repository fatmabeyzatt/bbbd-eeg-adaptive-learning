"""Streamlit page for deterministic, read-only offline attention replay."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import file_sha256
from bbbd_eeg.replay_demo import (
    FREE_SELECTION_ID,
    FREE_SELECTION_TITLE,
    SCENARIO_BANNER_DISCLAIMER,
    apply_resolved_scenario,
    build_source_binding,
    load_demo_manifest,
    normalize_scenario_selection,
    resolve_scenario_target,
    scenario_by_id,
    visible_scenarios,
)
from bbbd_eeg.replay_ui import (
    ANALYSIS_WARNING,
    CONSTANT_LABEL_WARNING,
    DISCLAIMER,
    ReplayCatalog,
    ReplayController,
    build_chart_model,
    build_event_view_model,
    create_probability_figure,
    full_sources_available,
    load_demo_catalog,
    load_replay_ui_config,
    load_verified_catalog,
    playback_interval_seconds,
    source_cache_identity,
)
from bbbd_eeg.demo_bundle import demo_source_binding

DATA_MODE_ENV = "BBBD_REPLAY_DATA"
DEMO_BUNDLE_ENV = "BBBD_DEMO_BUNDLE_DIR"
ONLINE_DEMO_BANNER = (
    "Örnek alt küme ile çalışan çevrim içi demo; önceden hesaplanmış tahminlerin "
    "offline oynatımı, canlı EEG değildir."
)
ONLINE_DEMO_CAPTION = (
    "Demo paketi 58 katılımcının 4'ünü içerir (her deneyde outer fold sırasına göre ilk "
    "iki katılımcı; performansa göre seçilmemiştir). Veri: BBBD (Madsen, Kuppa ve Parra), "
    "CC BY 4.0."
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


@st.cache_resource(show_spinner=False)
def _demo_manifest_for_identity(
    config_path: str,
    manifest_path: str,
    cache_identity: tuple[Any, ...],
    manifest_identity: tuple[Any, ...],
) -> dict[str, Any]:
    """Cache only a fully reproducible manifest bound to sources and file stat."""
    config = load_config(config_path)
    if source_cache_identity(config) != cache_identity:
        raise RuntimeError("Demo source identity yükleme sırasında değişti.")
    source = Path(manifest_path)
    stat = source.stat()
    current_manifest_identity = (
        file_sha256(source), int(stat.st_size), int(stat.st_mtime_ns)
    )
    if current_manifest_identity != manifest_identity:
        raise RuntimeError("Demo manifest identity yükleme sırasında değişti.")
    catalog = load_verified_catalog(config_path)
    binding = build_source_binding(config, catalog)
    manifest, _ = load_demo_manifest(
        source,
        catalog=catalog,
        source_binding=binding,
        require_reproducible=True,
    )
    return manifest


@st.cache_resource(show_spinner="Örnek demo paketi yükleniyor…")
def _demo_catalog_for_identity(
    bundle_dir: str, bundle_identity: tuple[Any, ...]
) -> ReplayCatalog:
    """Cache the hash-verified hosted-demo subset; identity binds the file bytes."""
    if _bundle_identity(bundle_dir) != bundle_identity:
        raise RuntimeError("Demo paketi yükleme sırasında değişti.")
    return load_demo_catalog(bundle_dir)


def _bundle_identity(bundle_dir: str) -> tuple[Any, ...]:
    rows = []
    for name in ("manifest.json", "replay_subset.csv"):
        source = Path(bundle_dir) / name
        stat = source.stat()
        rows.append((name, file_sha256(source), int(stat.st_size)))
    return tuple(rows)


def _load_online_demo(
    bundle_dir: str, manifest_path: str
) -> tuple[ReplayCatalog, dict[str, Any] | None]:
    catalog = _demo_catalog_for_identity(bundle_dir, _bundle_identity(bundle_dir))
    try:
        manifest, _ = load_demo_manifest(
            manifest_path,
            catalog=catalog,
            source_binding=demo_source_binding(catalog.source_manifest),
            require_reproducible=True,
        )
    except Exception:
        manifest = None
    return catalog, manifest


def resolve_data_mode(config_path: str) -> str:
    """full | demo; 'auto' (default) uses full outputs when all are present."""
    requested = os.environ.get(DATA_MODE_ENV, "auto").strip().lower()
    if requested in {"full", "demo"}:
        return requested
    if requested != "auto":
        raise ValueError(f"Geçersiz {DATA_MODE_ENV} değeri.")
    return "full" if full_sources_available(load_config(config_path)) else "demo"


def _load_demo_manifest(config_path: str, manifest_path: str) -> dict[str, Any]:
    config = load_config(config_path)
    source = Path(manifest_path)
    stat = source.stat()
    identity = (file_sha256(source), int(stat.st_size), int(stat.st_mtime_ns))
    return _demo_manifest_for_identity(
        config_path,
        manifest_path,
        source_cache_identity(config),
        identity,
    )


def _render_identity_banner(page_title: str, *, online_demo: bool = False) -> None:
    st.title(page_title)
    if online_demo:
        st.info(ONLINE_DEMO_BANNER, icon="🌐")
        st.caption(ONLINE_DEMO_CAPTION)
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
    *,
    reset_analysis: bool = True,
) -> ReplayController:
    selection = (participant_id, canonical_recording_id)
    previous = st.session_state.get("replay_selection")
    if previous != selection or "replay_controller" not in st.session_state:
        controller = ReplayController(catalog.recording(canonical_recording_id))
        st.session_state["replay_controller"] = controller
        st.session_state["replay_selection"] = selection
        if reset_analysis:
            st.session_state["analysis_mode_toggle"] = False
        st.session_state["timeline_slider"] = 0
        st.session_state["autoplay_last_tick"] = time.monotonic()
    return st.session_state["replay_controller"]


def _render_sidebar(
    catalog: ReplayCatalog,
    settings: dict[str, Any],
    demo_manifest: dict[str, Any] | None,
    *,
    demo_unavailable: bool,
) -> tuple[ReplayController, float, dict[str, Any] | None]:
    with st.sidebar:
        st.header("Kayıt oynatma")
        analysis_mode_before_widgets = bool(
            st.session_state.get("analysis_mode_toggle", False)
        )
        selected_before = str(
            st.session_state.get("demo_scenario_select", FREE_SELECTION_ID)
        )
        normalized = normalize_scenario_selection(
            demo_manifest,
            selected_before,
            analysis_mode=analysis_mode_before_widgets,
        )
        if normalized != selected_before:
            st.session_state["demo_scenario_select"] = normalized
            st.session_state["demo_applied_scenario_id"] = None
        visible = (
            visible_scenarios(
                demo_manifest, analysis_mode=analysis_mode_before_widgets
            )
            if demo_manifest is not None
            else ()
        )
        visible_by_id = {row["scenario_id"]: row for row in visible}
        scenario_ids = [FREE_SELECTION_ID, *visible_by_id]
        selected_scenario_id = st.selectbox(
            "Demo senaryosu",
            scenario_ids,
            format_func=lambda value: (
                FREE_SELECTION_TITLE
                if value == FREE_SELECTION_ID
                else visible_by_id[value]["title"]
            ),
            key="demo_scenario_select",
            disabled=demo_manifest is None,
        )
        if demo_unavailable:
            st.warning(
                "Demo senaryoları doğrulanamadı; serbest kayıt seçimi kullanılabilir."
            )
        active_scenario: dict[str, Any] | None = None
        resolved = None
        scenario_changed = False
        if selected_scenario_id != FREE_SELECTION_ID and demo_manifest is not None:
            active_scenario = scenario_by_id(
                demo_manifest,
                selected_scenario_id,
                analysis_mode=analysis_mode_before_widgets,
            )
            resolved = resolve_scenario_target(
                catalog,
                active_scenario,
                analysis_mode=analysis_mode_before_widgets,
            )
            scenario_changed = (
                st.session_state.get("demo_applied_scenario_id")
                != selected_scenario_id
            )
            if scenario_changed:
                st.session_state["experiment_filter"] = (
                    f"Deney {resolved.experiment_id}"
                )
                st.session_state["participant_select"] = active_scenario[
                    "participant_id"
                ]
                st.session_state["recording_select"] = active_scenario[
                    "public_recording_id"
                ]
        else:
            st.session_state["demo_applied_scenario_id"] = None
        demo_active = active_scenario is not None
        experiment_label = st.selectbox(
            "Deney filtresi",
            ["Tümü", "Deney 2", "Deney 3"],
            key="experiment_filter",
            disabled=demo_active,
        )
        experiment = {"Tümü": None, "Deney 2": 2, "Deney 3": 3}[experiment_label]
        participants = catalog.participants(experiment)
        participant = st.selectbox(
            "Katılımcı",
            participants,
            key="participant_select",
            disabled=demo_active,
        )
        options = catalog.recording_options(participant)
        public_ids = [option.public_id for option in options]
        selected_public_id = st.selectbox(
            "Kayıt",
            public_ids,
            key="recording_select",
            disabled=demo_active,
        )
        canonical_id = next(
            option.canonical_id for option in options if option.public_id == selected_public_id
        )
        controller = _ensure_controller(
            catalog,
            participant,
            canonical_id,
            reset_analysis=not demo_active,
        )
        if active_scenario is not None and resolved is not None and (
            scenario_changed
            or controller.recording.recording_id != resolved.canonical_recording_id
        ):
            apply_resolved_scenario(controller, resolved)
            st.session_state["timeline_slider"] = controller.cursor_index
            st.session_state["demo_applied_scenario_id"] = selected_scenario_id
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
    return controller, speed, active_scenario


def _render_scenario_banner(scenario: dict[str, Any] | None) -> None:
    if scenario is None:
        return
    st.info(f"**{scenario['title']}**\n\n{scenario['description']}")
    st.caption(SCENARIO_BANNER_DISCLAIMER)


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
    active_scenario: dict[str, Any] | None,
) -> None:
    interval = playback_interval_seconds(speed)

    @st.fragment(run_every=interval if controller.playing else None)
    def replay_fragment() -> None:
        active: ReplayController = st.session_state["replay_controller"]
        _render_scenario_banner(active_scenario)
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


def render_app(
    catalog: ReplayCatalog,
    settings: dict[str, Any],
    demo_manifest: dict[str, Any] | None = None,
    *,
    demo_unavailable: bool = False,
) -> None:
    """Render the page from a verified catalog; safe to call from AppTest."""
    st.set_page_config(page_title=settings["page_title"], layout="wide")
    _render_identity_banner(
        settings["page_title"], online_demo=catalog.data_mode == "demo"
    )
    controller, speed, active_scenario = _render_sidebar(
        catalog,
        settings,
        demo_manifest,
        demo_unavailable=demo_unavailable,
    )
    _render_replay_panel(controller, speed, settings, active_scenario)


def main() -> None:
    """Load verified sources and render; importing this module does not execute it."""
    config_path = os.environ.get("BBBD_CONFIG_PATH", "configs/default.yaml")
    ui_config_path = os.environ.get("BBBD_REPLAY_UI_CONFIG", "configs/replay_ui.yaml")
    demo_config_path = os.environ.get(
        "BBBD_REPLAY_DEMO_CONFIG", "configs/replay_demo_scenarios.yaml"
    )
    bundle_dir = os.environ.get(DEMO_BUNDLE_ENV, "demo_data")
    demo_manifest = None
    demo_unavailable = False
    try:
        settings = load_replay_ui_config(ui_config_path)
        if resolve_data_mode(config_path) == "demo":
            catalog, demo_manifest = _load_online_demo(bundle_dir, demo_config_path)
            demo_unavailable = demo_manifest is None
        else:
            catalog = _load_catalog(config_path)
    except Exception as error:  # Streamlit must fail closed without source paths in UI.
        st.set_page_config(
            page_title="Çevrimdışı Kayıt Oynatma — kaynak doğrulama hatası",
            layout="wide",
        )
        st.error("Doğrulanmış çevrimdışı kayıt kaynakları yüklenemedi. Arayüz başlatılmadı.")
        st.caption(f"Hata türü: {type(error).__name__}")
        return
    if catalog.data_mode == "full":
        try:
            demo_manifest = _load_demo_manifest(config_path, demo_config_path)
        except Exception:
            demo_unavailable = True
    render_app(
        catalog,
        settings,
        demo_manifest,
        demo_unavailable=demo_unavailable,
    )


if __name__ == "__main__":
    main()
