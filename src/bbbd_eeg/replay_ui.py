"""UI-independent presentation helpers for verified offline attention replay."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from pathlib import Path
import time
from typing import Any, Iterator, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd
import yaml

from bbbd_eeg.config import load_config
from bbbd_eeg.offline_replay import (
    ReplayCursor,
    ReplayRecording,
    ReplaySnapshot,
    SOURCE_BINDINGS,
    build_canonical_replay_table,
    build_replay_recording,
    guidance_for_state,
    offline_replay_config_sha256,
    offline_replay_run_signature,
)


EXPECTED_REPLAY_CONFIG_SHA256 = (
    "3d8788eb941a1470094c2241b1d41b7e336e2eff23c2d938d424a9d4551d906b"
)
EXPECTED_REPLAY_RUN_SIGNATURE = (
    "ee7cf9a56804bf7f030153d4a567e160db1ffd4af98007c40aa40751ff6b862d"
)
REAL_TEMPORAL_STATES = (
    "NORMAL",
    "WATCH",
    "SUSTAINED_DISTRACTION",
    "RECOVERY",
)
STATE_PRESENTATION = {
    "NORMAL": {
        "label": "Dikkat göstergeleri dengeli",
        "icon": "✓",
        "theme_key": "normal",
    },
    "WATCH": {
        "label": "Olası dikkat azalması izleniyor",
        "icon": "!",
        "theme_key": "watch",
    },
    "SUSTAINED_DISTRACTION": {
        "label": "Süreklilik gösteren dikkat azalması olabilir",
        "icon": "!!",
        "theme_key": "sustained_distraction",
    },
    "RECOVERY": {
        "label": "Dikkat göstergeleri yeniden dengeleniyor",
        "icon": "↗",
        "theme_key": "recovery",
    },
}
GUIDANCE_DISCLAIMER = (
    "Bu öneri, doğrulanmış bir eğitim müdahalesi değil; prototip arayüz davranışıdır."
)
ANALYSIS_WARNING = (
    "Analiz modu gerçek etiketi gösterir; bu bilgi model girdisi veya kayıt seçimi değildir."
)
CONSTANT_LABEL_WARNING = (
    "BBBD kayıt etiketi kayıt boyunca sabittir ve gerçek kayıt-içi dikkat "
    "geçişlerini temsil etmez."
)
ANALYSIS_LABELS = {
    0: "Dikkatli",
    1: "Dikkati dağılmış — ikili görev",
}
ANALYSIS_LABEL_DESCRIPTION = (
    "Bu etiket kayıt boyunca sabittir; model girdisi veya kayıt seçimi değildir."
)
DISCLAIMER = (
    "Bu arayüz araştırma ve demonstrasyon amaçlıdır. Gösterilen değerler kesin dikkat "
    "ölçümü veya tıbbi değerlendirme değildir."
)


def load_replay_ui_config(path: str | Path = "configs/replay_ui.yaml") -> dict[str, Any]:
    """Load and validate presentation-only UI settings."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Replay UI config bulunamadı: {source}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Replay UI config sözlük olmalıdır.")
    validate_replay_ui_config(payload)
    return payload


def validate_replay_ui_config(settings: Mapping[str, Any]) -> None:
    required = {
        "page_title",
        "default_playback_speed",
        "allowed_playback_speeds",
        "chart_history_seconds",
        "host",
        "port",
        "analysis_mode_default",
        "theme",
    }
    missing = sorted(required.difference(settings))
    if missing:
        raise ValueError("Replay UI config alanları eksik: " + ", ".join(missing))
    if settings["analysis_mode_default"] is not False:
        raise ValueError("Replay UI analysis mode varsayılanı false olmalıdır.")
    if settings["host"] != "127.0.0.1":
        raise ValueError("Replay UI varsayılan host yalnız 127.0.0.1 olabilir.")
    port = settings["port"]
    if not isinstance(port, int) or isinstance(port, bool) or not 1024 <= port <= 65535:
        raise ValueError("Replay UI port 1024..65535 aralığında bir tamsayı olmalıdır.")
    speeds = settings["allowed_playback_speeds"]
    expected_speeds = [0.5, 1.0, 2.0, 5.0, 10.0]
    if not isinstance(speeds, list) or [float(value) for value in speeds] != expected_speeds:
        raise ValueError("Replay UI playback speed listesi sabit 0.5/1/2/5/10 olmalıdır.")
    if float(settings["default_playback_speed"]) not in expected_speeds:
        raise ValueError("Replay UI varsayılan playback speed izinli değildir.")
    if float(settings["chart_history_seconds"]) <= 0:
        raise ValueError("Replay UI chart history süresi pozitif olmalıdır.")
    if not isinstance(settings["page_title"], str) or not settings["page_title"].strip():
        raise ValueError("Replay UI page title boş olamaz.")
    theme = settings["theme"]
    if not isinstance(theme, dict) or set(theme) != {
        "normal", "watch", "sustained_distraction", "recovery"
    }:
        raise ValueError("Replay UI theme dört authoritative state rengini içermelidir.")
    if any(not isinstance(value, str) or not value.startswith("#") for value in theme.values()):
        raise ValueError("Replay UI theme renkleri hex biçiminde olmalıdır.")


def playback_interval_seconds(speed: float) -> float:
    """Return the native UI timer interval for the canonical two-second stride."""
    value = float(speed)
    if value not in {0.5, 1.0, 2.0, 5.0, 10.0}:
        raise ValueError("Desteklenmeyen playback speed.")
    return 2.0 / value


def source_cache_identity(config: Mapping[str, Any]) -> tuple[Any, ...]:
    """Build a cheap cache key bound to configured hashes, signatures, size, and mtime."""
    settings = config["offline_replay"]
    rows: list[tuple[Any, ...]] = []
    for name, (path_key, hash_key) in sorted(SOURCE_BINDINGS.items()):
        source = Path(settings[path_key])
        if not source.is_file():
            raise FileNotFoundError(f"Offline replay kaynağı bulunamadı: {name}")
        stat = source.stat()
        rows.append(
            (
                name,
                settings[hash_key],
                int(stat.st_size),
                int(stat.st_mtime_ns),
            )
        )
    return (
        offline_replay_config_sha256(settings),
        settings["full_calibration_run_signature"],
        settings["uncertainty_run_signature"],
        settings["full_temporal_run_signature"],
        settings["temporal_bootstrap_run_signature"],
        tuple(rows),
    )


@dataclass(frozen=True)
class RecordingOption:
    public_id: str
    canonical_id: str = field(repr=False)


@dataclass(frozen=True)
class ReplayCatalog:
    """Read-only catalog backed by the canonical table built by the replay core."""

    _table: pd.DataFrame = field(repr=False)
    validation: dict[str, Any]
    source_manifest: dict[str, Any] = field(repr=False)
    config_sha256: str
    run_signature: str
    data_mode: str = "full"

    @property
    def row_count(self) -> int:
        return int(len(self._table))

    @property
    def recording_count(self) -> int:
        return int(self._table["recording_id"].nunique())

    @property
    def participant_count(self) -> int:
        return int(self._table["participant_id"].nunique())

    @property
    def memory_bytes(self) -> int:
        return int(self._table.memory_usage(index=True, deep=True).sum())

    def participants(self, experiment: int | None = None) -> list[str]:
        rows = self._table
        if experiment is not None:
            rows = rows.loc[rows["experiment_id"] == int(experiment)]
        return sorted(rows["participant_id"].astype(str).unique().tolist())

    def participants_for_fold(self, outer_fold: int) -> list[str]:
        rows = self._table.loc[self._table["outer_fold"] == int(outer_fold)]
        return sorted(rows["participant_id"].astype(str).unique().tolist())

    def recording_options(self, participant_id: str) -> list[RecordingOption]:
        rows = self._table.loc[self._table["participant_id"] == participant_id]
        if rows.empty:
            raise ValueError(f"Participant bulunamadı: {participant_id}")
        options: list[RecordingOption] = []
        for canonical_id in sorted(rows["recording_id"].astype(str).unique()):
            recording = build_replay_recording(self._table, canonical_id)
            public_id = str(recording.events[0].as_dict(analysis_mode=False)["recording_id"])
            options.append(RecordingOption(public_id=public_id, canonical_id=canonical_id))
        return options

    def recording(self, canonical_id: str) -> ReplayRecording:
        # build_replay_recording creates new event dictionaries, so browser sessions never
        # share mutable cursor/event state through the global catalog cache.
        return build_replay_recording(self._table, canonical_id)

    def canonical_recordings(
        self,
    ) -> Iterator[tuple[RecordingOption, ReplayRecording]]:
        """Yield recordings in fold/participant/public-ID canonical order."""
        grouped: list[
            tuple[tuple[int, str, str], str, pd.DataFrame]
        ] = []
        for canonical_id, rows in self._table.groupby("recording_id", sort=False):
            canonical = str(canonical_id)
            first = build_replay_recording(rows.iloc[:1], canonical)
            public_id = str(
                first.events[0].as_dict(analysis_mode=False)["recording_id"]
            )
            key = (first.outer_fold, first.participant_id, public_id)
            grouped.append((key, canonical, rows))
        for (_, _, public_id), canonical, rows in sorted(
            grouped, key=lambda item: item[0]
        ):
            yield (
                RecordingOption(public_id=public_id, canonical_id=canonical),
                build_replay_recording(rows, canonical),
            )


def find_sustained_manual_target(
    catalog: ReplayCatalog,
    *,
    theme: Mapping[str, str],
) -> dict[str, Any]:
    """Find the first deterministic public sustained event for manual UI review."""
    for participant_id in catalog.participants():
        for option in catalog.recording_options(participant_id):
            recording = catalog.recording(option.canonical_id)
            for cursor_index, event in enumerate(recording.events):
                if str(event.data["temporal_state"]) != "SUSTAINED_DISTRACTION":
                    continue
                controller = ReplayController(recording, cursor_index=cursor_index)
                view = build_event_view_model(
                    controller.snapshot(), analysis_mode=False, theme=theme
                )
                if not view["guidance"]["message"]:
                    continue
                if view["identity"]["recording_id"] != option.public_id:
                    raise RuntimeError("Public recording kimliği hedef seçiminde değişti.")
                return {
                    "participant_id": participant_id,
                    "public_recording_id": option.public_id,
                    "event_number": cursor_index + 1,
                    "event_count": len(recording.events),
                    "start_seconds": float(view["progress"]["start_seconds"]),
                }
    raise RuntimeError("Manuel görsel doğrulama için sustained event bulunamadı.")


@lru_cache(maxsize=4)
def _load_verified_catalog_cached(
    config_path: str,
    cache_identity: tuple[Any, ...],
) -> ReplayCatalog:
    config = load_config(config_path)
    if source_cache_identity(config) != cache_identity:
        raise RuntimeError("Replay source cache identity yükleme sırasında değişti.")
    table, validation, manifest = build_canonical_replay_table(config)
    settings = config["offline_replay"]
    config_hash = offline_replay_config_sha256(settings)
    run_signature = offline_replay_run_signature(settings, manifest)
    if config_hash != EXPECTED_REPLAY_CONFIG_SHA256:
        raise RuntimeError("Offline replay config hash değişti; UI yüklenmedi.")
    if run_signature != EXPECTED_REPLAY_RUN_SIGNATURE:
        raise RuntimeError("Offline replay run signature değişti; UI yüklenmedi.")
    return ReplayCatalog(
        _table=table,
        validation=deepcopy(validation),
        source_manifest=deepcopy(manifest),
        config_sha256=config_hash,
        run_signature=run_signature,
    )


def load_verified_catalog(
    config_path: str | Path = "configs/default.yaml",
) -> ReplayCatalog:
    """Load the verified replay catalog with source-bound process-local caching."""
    path = str(Path(config_path))
    config = load_config(path)
    return _load_verified_catalog_cached(path, source_cache_identity(config))


def clear_catalog_cache() -> None:
    _load_verified_catalog_cached.cache_clear()


def full_sources_available(config: Mapping[str, Any]) -> bool:
    """True when every verified full replay source file is present locally."""
    settings = config["offline_replay"]
    return all(Path(settings[path_key]).is_file() for path_key, _ in SOURCE_BINDINGS.values())


def load_demo_catalog(bundle_dir: str | Path = "demo_data") -> ReplayCatalog:
    """Load the committed, hash-verified demo subset (no full outputs required)."""
    from bbbd_eeg.demo_bundle import demo_source_binding, load_demo_table

    table, manifest = load_demo_table(bundle_dir)
    binding = demo_source_binding(manifest)
    return ReplayCatalog(
        _table=table,
        validation={"data_mode": "demo", **deepcopy(manifest["counts"])},
        source_manifest=deepcopy(manifest),
        config_sha256=binding["offline_replay_config_sha256"],
        run_signature=binding["offline_replay_run_signature"],
        data_mode="demo",
    )


@dataclass
class ReplayController:
    """Per-browser-session cursor and playback state."""

    recording: ReplayRecording
    analysis_mode: bool = False
    cursor_index: int = 0
    playing: bool = False

    def __post_init__(self) -> None:
        self.cursor_index = int(self.cursor_index)
        if not 0 <= self.cursor_index < len(self.recording.events):
            raise ValueError("Replay cursor index kayıt sınırları dışında.")

    @property
    def event_count(self) -> int:
        return len(self.recording.events)

    @property
    def completed(self) -> bool:
        return self.cursor_index == self.event_count - 1

    def snapshot(self) -> ReplaySnapshot:
        cursor = ReplayCursor(self.recording, analysis_mode=self.analysis_mode)
        window_id = str(self.recording.events[self.cursor_index].data["window_id"])
        return cursor.seek_window(window_id)

    def next(self) -> ReplaySnapshot:
        if not self.completed:
            self.cursor_index += 1
        if self.completed:
            self.playing = False
        return self.snapshot()

    def previous(self) -> ReplaySnapshot:
        self.playing = False
        self.cursor_index = max(0, self.cursor_index - 1)
        return self.snapshot()

    def reset(self) -> ReplaySnapshot:
        self.playing = False
        self.cursor_index = 0
        return self.snapshot()

    def end(self) -> ReplaySnapshot:
        self.playing = False
        self.cursor_index = self.event_count - 1
        return self.snapshot()

    def seek(self, index: int) -> ReplaySnapshot:
        value = int(index)
        if not 0 <= value < self.event_count:
            raise ValueError("Replay seek index kayıt sınırları dışında.")
        self.playing = False
        self.cursor_index = value
        return self.snapshot()

    def play(self) -> None:
        if not self.completed:
            self.playing = True

    def pause(self) -> None:
        self.playing = False

    def autoplay_step(self) -> ReplaySnapshot:
        if self.playing:
            return self.next()
        return self.snapshot()

    def replace_recording(self, recording: ReplayRecording) -> ReplaySnapshot:
        self.recording = recording
        self.analysis_mode = False
        self.cursor_index = 0
        self.playing = False
        return self.snapshot()

    def set_analysis_mode(self, enabled: bool) -> ReplaySnapshot:
        self.analysis_mode = bool(enabled)
        return self.snapshot()


def build_event_view_model(
    snapshot: ReplaySnapshot,
    *,
    analysis_mode: bool,
    theme: Mapping[str, str],
) -> dict[str, Any]:
    """Create a label-safe render model from a core replay snapshot."""
    event = dict(snapshot.event)
    state = str(event["temporal_state"])
    if state not in STATE_PRESENTATION:
        raise ValueError(f"Bilinmeyen authoritative temporal state: {state}")
    presentation = STATE_PRESENTATION[state]
    guidance = guidance_for_state(
        state, model_disagreement=bool(event["model_disagreement"])
    )
    model = {
        "progress": {
            "cursor_index": int(snapshot.cursor_index),
            "event_number": int(snapshot.cursor_index + 1),
            "event_count": int(snapshot.event_count),
            "completed": bool(snapshot.completed),
            "start_seconds": float(event["start_seconds"]),
            "window_duration_seconds": float(event["window_duration_seconds"]),
            "stride_seconds": float(event["stride_seconds"]),
        },
        "identity": {
            "experiment_id": int(event["experiment_id"]),
            "participant_id": str(event["participant_id"]),
            "recording_id": str(event["recording_id"]),
            "window_id": str(event["window_id"]),
        },
        "state": {
            "code": state,
            "label": presentation["label"],
            "icon": presentation["icon"],
            "color": str(theme[presentation["theme_key"]]),
            "alarm_active": bool(event["temporal_alarm_active"]),
        },
        "probabilities": {
            "calibrated_lr": float(event["calibrated_lr_probability"]),
            "smoothed": float(event["smoothed_probability"]),
            "instantaneous_threshold": 0.5,
            "temporal_threshold": float(event["temporal_threshold"]),
        },
        "uncertainty": {
            "lr_normalized_entropy": float(event["lr_normalized_entropy"]),
            "lr_margin_uncertainty": float(event["lr_margin_uncertainty"]),
            "calibrated_lr": float(event["calibrated_lr_probability"]),
            "calibrated_svm": float(event["calibrated_svm_probability"]),
            "calibrated_rf": float(event["calibrated_rf_probability"]),
            "lr_vote": int(event["lr_vote"]),
            "svm_vote": int(event["svm_vote"]),
            "rf_vote": int(event["rf_vote"]),
            "vote_pattern": str(event["vote_pattern"]),
            "model_disagreement": bool(event["model_disagreement"]),
            "disagreement_message": (
                "Modeller aynı tahminde birleşmiyor."
                if bool(event["model_disagreement"])
                else "Modeller aynı sınıf tahmininde birleşiyor."
            ),
        },
        "guidance": {
            "message": guidance["learning_guidance"],
            "disclaimer": GUIDANCE_DISCLAIMER if guidance["learning_guidance"] else None,
        },
    }
    if analysis_mode:
        if "true_label" not in event or "true_label_name" not in event:
            raise ValueError("Analysis mode için ground-truth alanları eksik.")
        prediction = int(event["instantaneous_lr_prediction"])
        true_label = int(event["true_label"])
        model["analysis"] = {
            "true_label": true_label,
            "true_label_name": str(event["true_label_name"]),
            "display_label": ANALYSIS_LABELS[true_label],
            "description": ANALYSIS_LABEL_DESCRIPTION,
            "instantaneous_prediction": prediction,
            "instantaneous_prediction_label": ANALYSIS_LABELS[prediction],
            "prediction_correct": prediction == true_label,
            "warning": CONSTANT_LABEL_WARNING,
        }
    else:
        forbidden = {"true_label", "true_label_name", "condition", "analysis"}
        if forbidden.intersection(event) or "analysis" in model:
            raise RuntimeError("Public replay view-model ground-truth sızıntısı içeriyor.")
    return model


def build_chart_model(
    recording: ReplayRecording,
    cursor_index: int,
    *,
    analysis_mode: bool,
    history_seconds: float,
) -> dict[str, Any]:
    """Prepare the current recording's label-safe probability history."""
    if not 0 <= cursor_index < len(recording.events):
        raise ValueError("Chart cursor index kayıt sınırları dışında.")
    current_time = float(recording.events[cursor_index].data["start_seconds"])
    recording_end_time = max(
        0.0,
        float(recording.events[-1].data["start_seconds"]),
    )
    x_axis_max = max(
        recording_end_time,
        float(recording.events[-1].data["window_duration_seconds"]),
        1.0,
    )
    start_time = max(
        float(recording.events[0].data["start_seconds"]),
        current_time - float(history_seconds),
    )
    rows: list[dict[str, Any]] = []
    for event_wrapper in recording.events[: cursor_index + 1]:
        event = event_wrapper.as_dict(analysis_mode=analysis_mode)
        if float(event["start_seconds"]) < start_time:
            continue
        row = {
            "time_seconds": float(event["start_seconds"]),
            "lr_probability": float(event["calibrated_lr_probability"]),
            "smoothed_probability": float(event["smoothed_probability"]),
            "instantaneous_threshold": 0.5,
            "temporal_threshold": float(event["temporal_threshold"]),
        }
        if analysis_mode:
            row["ground_truth"] = int(event["true_label"])
        rows.append(row)
    frame = pd.DataFrame(rows)
    model: dict[str, Any] = {
        "series": frame,
        "cursor_time": current_time,
        "recording_end_time": recording_end_time,
        "x_range": (0.0, x_axis_max),
        "y_range": (0.0, 1.0),
        "analysis_mode": bool(analysis_mode),
    }
    if not analysis_mode and any(
        "ground" in column or "label" in column or "condition" in column
        for column in frame.columns
    ):
        raise RuntimeError("Public chart ground-truth sızıntısı içeriyor.")
    return model


def create_probability_figure(chart: Mapping[str, Any]) -> Figure:
    """Render a compact Matplotlib figure from the pure chart model."""
    frame = chart["series"]
    figure, axis = plt.subplots(figsize=(10.5, 3.4), constrained_layout=True)
    axis.plot(
        frame["time_seconds"], frame["lr_probability"],
        label="Kalibre LR olasılığı", color="#6F42C1", linewidth=1.7,
        marker="o", markersize=4.5,
    )
    axis.plot(
        frame["time_seconds"], frame["smoothed_probability"],
        label="Zamansal yumuşatılmış olasılık", color="#0B7285", linewidth=2.0,
        marker="o", markersize=4.5,
    )
    axis.axhline(
        0.5, label="Anlık eşik (0,5)", color="#6C757D",
        linestyle="--", linewidth=1.1,
    )
    axis.axhline(
        float(frame["temporal_threshold"].iloc[-1]),
        label="Seçili temporal eşik", color="#C92A2A", linestyle=":", linewidth=1.4,
    )
    if bool(chart["analysis_mode"]) and "ground_truth" in frame:
        axis.step(
            frame["time_seconds"], frame["ground_truth"], where="post",
            label="Gerçek etiket (model tahmini değil)", color="#212529",
            alpha=0.75, linewidth=2.4, zorder=4,
        )
    axis.axvline(
        float(chart["cursor_time"]), color="#F08C00", linewidth=1.6,
        label="Mevcut zaman", zorder=5,
    )
    axis.set_xlim(*chart["x_range"])
    axis.set_ylim(*chart["y_range"])
    axis.set_xlabel("Kayıta göre zaman (saniye)")
    axis.set_ylabel("Dikkat dağınıklığı olasılığı")
    axis.grid(alpha=0.18)
    axis.legend(loc="upper left", ncols=2, fontsize=8)
    return figure


def benchmark_catalog_loading(
    config_path: str | Path = "configs/default.yaml",
    ui_config_path: str | Path = "configs/replay_ui.yaml",
) -> dict[str, Any]:
    """Measure verified first load, cache hit, and one recording view preparation."""
    clear_catalog_cache()
    start = time.perf_counter()
    catalog = load_verified_catalog(config_path)
    first_seconds = time.perf_counter() - start
    start = time.perf_counter()
    cached = load_verified_catalog(config_path)
    cache_seconds = time.perf_counter() - start
    participant = catalog.participants_for_fold(0)[0]
    option = catalog.recording_options(participant)[0]
    start = time.perf_counter()
    recording = catalog.recording(option.canonical_id)
    controller = ReplayController(recording)
    view = build_event_view_model(
        controller.snapshot(), analysis_mode=False,
        theme=load_replay_ui_config(ui_config_path)["theme"],
    )
    view_seconds = time.perf_counter() - start
    if cached is not catalog or "analysis" in view:
        raise RuntimeError("Replay UI cache/view doğrulaması başarısız.")
    return {
        "first_load_seconds": first_seconds,
        "cached_load_seconds": cache_seconds,
        "view_model_seconds": view_seconds,
        "canonical_row_count": catalog.row_count,
        "canonical_memory_bytes": catalog.memory_bytes,
    }


def cache_identity_sha256(identity: tuple[Any, ...]) -> str:
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()
