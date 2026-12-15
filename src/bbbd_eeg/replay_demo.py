"""Deterministic, provenance-bound presentation scenarios for offline replay."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

import yaml

from bbbd_eeg.evaluation_checkpoint import file_sha256
from bbbd_eeg.offline_replay import ReplayRecording, offline_replay_config_sha256
from bbbd_eeg.replay_ui import ReplayCatalog, ReplayController


SCHEMA_VERSION = 1
GENERATION_PROTOCOL_VERSION = "offline_replay_demo_scenarios_v1"
MINIMUM_HISTORY_WINDOWS = 5
DUPLICATE_TARGET_POLICY = "reject"
FREE_SELECTION_ID = "free_selection"
FREE_SELECTION_TITLE = "Serbest kayıt seçimi"
CANONICAL_ORDERING = [
    "outer_fold",
    "participant_id",
    "public_recording_id",
    "start_sample",
    "window_id",
]
EXPECTED_REPLAY_CONFIG_SHA256 = (
    "3d8788eb941a1470094c2241b1d41b7e336e2eff23c2d938d424a9d4551d906b"
)
EXPECTED_REPLAY_RUN_SIGNATURE = (
    "ee7cf9a56804bf7f030153d4a567e160db1ffd4af98007c40aa40751ff6b862d"
)
EXPECTED_COMPLETION_SHA256 = (
    "999141b29118d497dbc9e939c0b107e74c9b1c9c5323974ad7c62c4791750d18"
)
EXPECTED_TEMPORAL_SHA256 = (
    "98e28bc2e424257f00d6fc8a1d307162a1fa2addb251c598854e01c7ec524c27"
)
EXPECTED_UNCERTAINTY_SHA256 = (
    "6d65d7e9b189842d2e9536a84442b5b48fbfd9bb960de6404ca01e1c8ebda338"
)
PUBLIC_RECORDING_RE = re.compile(r"^replay-recording-[0-9a-f]{16}$")
ABSOLUTE_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\\\\)")
SCENARIO_BANNER_DISCLAIMER = (
    "Bu kısayol, arayüz davranışını göstermek için deterministik olarak "
    "seçilmiştir; model performansı veya genellenebilir başarı örneği değildir."
)


SCENARIO_SPECS: tuple[dict[str, Any], ...] = (
    {
        "scenario_id": "normal_context",
        "title": "Dengeli gösterge örneği",
        "description": "Dengeli temporal göstergelerin görüldüğü ilk uygun canonical pencere.",
        "visibility": "public",
    },
    {
        "scenario_id": "watch_context",
        "title": "İzleme durumu örneği",
        "description": "İzleme durumunun görüldüğü ilk uygun canonical pencere.",
        "visibility": "public",
    },
    {
        "scenario_id": "sustained_guidance",
        "title": "Süreklilik gösteren dikkat azalması",
        "description": "Sustained durum ve prototip guidance mesajının birlikte görüldüğü ilk uygun pencere.",
        "visibility": "public",
    },
    {
        "scenario_id": "recovery_context",
        "title": "Toparlanma durumu örneği",
        "description": "Aynı kayıttaki sustained durumdan sonra gelen ilk uygun toparlanma penceresi.",
        "visibility": "public",
    },
    {
        "scenario_id": "model_disagreement",
        "title": "Model uyuşmazlığı örneği",
        "description": "Model oylarının uyuşmadığı ilk uygun canonical pencere.",
        "visibility": "public",
    },
    {
        "scenario_id": "analysis_prediction_limit",
        "title": "Analiz: tahmin sınırlılığı örneği",
        "description": "Anlık LR tahmini ile kayıt etiketinin eşleşmediği ilk uygun canonical pencere.",
        "visibility": "analysis_only",
    },
)
SPEC_BY_ID = {row["scenario_id"]: row for row in SCENARIO_SPECS}


class DemoScenarioError(RuntimeError):
    """Base exception for invalid or unavailable demo scenarios."""


class StaleDemoManifestError(DemoScenarioError):
    """Raised when a manifest no longer matches verified scientific sources."""


@dataclass(frozen=True)
class ResolvedScenario:
    """Internal replay target; canonical ID is never serialized or rendered."""

    scenario: dict[str, Any]
    recording: ReplayRecording
    canonical_recording_id: str
    cursor_index: int
    experiment_id: int


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_source_binding(
    config: Mapping[str, Any], catalog: ReplayCatalog
) -> dict[str, str]:
    """Return and validate the exact scientific identities used by scenarios."""
    settings = config["offline_replay"]
    binding = {
        "offline_replay_config_sha256": offline_replay_config_sha256(dict(settings)),
        "offline_replay_run_signature": str(catalog.run_signature),
        "completion_marker_sha256": file_sha256(settings["completion_marker"]),
        "full_temporal_predictions_sha256": file_sha256(
            settings["temporal_predictions"]
        ),
        "uncertainty_predictions_sha256": file_sha256(
            settings["uncertainty_predictions"]
        ),
    }
    expected = {
        "offline_replay_config_sha256": EXPECTED_REPLAY_CONFIG_SHA256,
        "offline_replay_run_signature": EXPECTED_REPLAY_RUN_SIGNATURE,
        "completion_marker_sha256": EXPECTED_COMPLETION_SHA256,
        "full_temporal_predictions_sha256": EXPECTED_TEMPORAL_SHA256,
        "uncertainty_predictions_sha256": EXPECTED_UNCERTAINTY_SHA256,
    }
    if binding != expected:
        mismatched = sorted(key for key in expected if binding.get(key) != expected[key])
        raise StaleDemoManifestError(
            "Demo source binding uyuşmuyor: " + ", ".join(mismatched)
        )
    return binding


def _is_eligible(
    scenario_id: str,
    public_event: Mapping[str, Any],
    *,
    analysis_event: Mapping[str, Any] | None,
    has_prior_sustained: bool,
) -> bool:
    state = str(public_event["temporal_state"])
    if scenario_id == "normal_context":
        return (
            state == "NORMAL"
            and not bool(public_event["temporal_alarm_active"])
            and public_event["learning_guidance"] is None
        )
    if scenario_id == "watch_context":
        return state == "WATCH"
    if scenario_id == "sustained_guidance":
        return (
            state == "SUSTAINED_DISTRACTION"
            and bool(public_event["temporal_alarm_active"])
            and public_event["learning_guidance"] is not None
        )
    if scenario_id == "recovery_context":
        return state == "RECOVERY" and has_prior_sustained
    if scenario_id == "model_disagreement":
        return bool(public_event["model_disagreement"])
    if scenario_id == "analysis_prediction_limit":
        if analysis_event is None:
            raise DemoScenarioError("Analysis-only seçim için analysis event gerekli.")
        return int(analysis_event["instantaneous_lr_prediction"]) != int(
            analysis_event["true_label"]
        )
    raise DemoScenarioError(f"Bilinmeyen demo scenario: {scenario_id}")


def _scenario_row(
    spec: Mapping[str, Any],
    *,
    recording: ReplayRecording,
    public_recording_id: str,
    event_index: int,
    public_event: Mapping[str, Any],
) -> dict[str, Any]:
    analysis_required = spec["visibility"] == "analysis_only"
    row = {
        "scenario_id": str(spec["scenario_id"]),
        "title": str(spec["title"]),
        "description": str(spec["description"]),
        "visibility": str(spec["visibility"]),
        "participant_id": recording.participant_id,
        "outer_fold": int(recording.outer_fold),
        "public_recording_id": public_recording_id,
        "event_number": int(event_index + 1),
        "event_count": int(len(recording.events)),
        "recording_relative_seconds": float(public_event["start_seconds"]),
        "expected_temporal_state": str(public_event["temporal_state"]),
        "expected_alarm_active": bool(public_event["temporal_alarm_active"]),
        "expected_guidance_present": bool(public_event["learning_guidance"]),
        "expected_disagreement": bool(public_event["model_disagreement"]),
        "analysis_required": analysis_required,
    }
    if analysis_required:
        row["expected_prediction_match"] = False
    return row


def generate_demo_manifest(
    catalog: ReplayCatalog,
    source_binding: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Select canonical-first scenarios without performance ranking."""
    selected: dict[str, dict[str, Any]] = {}
    eligibility = {spec["scenario_id"]: 0 for spec in SCENARIO_SPECS}
    recordings = sorted(
        catalog.canonical_recordings(),
        key=lambda item: (
            int(item[1].outer_fold),
            str(item[1].participant_id),
            str(item[0].public_id),
        ),
    )
    for option, recording in recordings:
        ordered_indices = sorted(
            range(len(recording.events)),
            key=lambda index: (
                int(recording.events[index].data["start_sample"]),
                str(recording.events[index].data["window_id"]),
            ),
        )
        prior_sustained = False
        for ordinal, event_index in enumerate(ordered_indices):
            wrapper = recording.events[event_index]
            public = wrapper.as_dict(analysis_mode=False)
            if ordinal >= MINIMUM_HISTORY_WINDOWS:
                for spec in SCENARIO_SPECS:
                    scenario_id = str(spec["scenario_id"])
                    analysis = (
                        wrapper.as_dict(analysis_mode=True)
                        if spec["visibility"] == "analysis_only"
                        else None
                    )
                    if _is_eligible(
                        scenario_id,
                        public,
                        analysis_event=analysis,
                        has_prior_sustained=prior_sustained,
                    ):
                        eligibility[scenario_id] += 1
                        if scenario_id not in selected:
                            selected[scenario_id] = _scenario_row(
                                spec,
                                recording=recording,
                                public_recording_id=option.public_id,
                                event_index=event_index,
                                public_event=public,
                            )
            if str(public["temporal_state"]) == "SUSTAINED_DISTRACTION":
                prior_sustained = True
    missing = [spec["scenario_id"] for spec in SCENARIO_SPECS if spec["scenario_id"] not in selected]
    if missing:
        raise DemoScenarioError(
            "Uygun deterministic demo adayı bulunamadı: " + ", ".join(missing)
        )
    scenarios = [selected[spec["scenario_id"]] for spec in SCENARIO_SPECS]
    targets = [
        (row["participant_id"], row["public_recording_id"], row["event_number"])
        for row in scenarios
    ]
    if len(targets) != len(set(targets)):
        raise DemoScenarioError(
            "Duplicate demo hedefi bulundu; politika duplicate hedefleri reddeder."
        )
    base = {
        "schema_version": SCHEMA_VERSION,
        "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
        "source_binding": dict(source_binding),
        "canonical_ordering": list(CANONICAL_ORDERING),
        "minimum_history_windows": MINIMUM_HISTORY_WINDOWS,
        "duplicate_target_policy": DUPLICATE_TARGET_POLICY,
        "scenarios": scenarios,
    }
    manifest = dict(base)
    manifest["manifest_config_sha256"] = _canonical_hash(base)
    validate_manifest_structure(manifest, expected_source_binding=source_binding)
    return manifest, eligibility


def serialize_manifest(manifest: Mapping[str, Any]) -> bytes:
    """Serialize manifest deterministically as UTF-8 YAML."""
    validate_manifest_structure(manifest)
    text = yaml.safe_dump(
        dict(manifest),
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=100,
        line_break="\n",
    )
    return text.encode("utf-8")


def _walk_payload(value: Any, *, key: str = "") -> None:
    forbidden_keys = {
        "true_label",
        "true_label_name",
        "condition",
        "recording_id",
        "canonical_recording_id",
        "generation_timestamp",
        "timestamp",
    }
    if isinstance(value, Mapping):
        for child_key, child_value in value.items():
            name = str(child_key)
            if name in forbidden_keys:
                raise DemoScenarioError(f"Manifest yasak alan içeriyor: {name}")
            _walk_payload(child_value, key=name)
    elif isinstance(value, list):
        for child in value:
            _walk_payload(child, key=key)
    elif isinstance(value, str) and ABSOLUTE_PATH_RE.match(value):
        raise DemoScenarioError(f"Manifest mutlak yol içeriyor: {key}")


def validate_manifest_structure(
    manifest: Mapping[str, Any],
    *,
    expected_source_binding: Mapping[str, str] | None = None,
) -> None:
    """Validate deterministic schema, source binding, visibility, and leakage."""
    if not isinstance(manifest, Mapping):
        raise DemoScenarioError("Demo manifest sözlük olmalıdır.")
    expected_top = {
        "schema_version",
        "generation_protocol_version",
        "source_binding",
        "canonical_ordering",
        "minimum_history_windows",
        "duplicate_target_policy",
        "scenarios",
        "manifest_config_sha256",
    }
    if set(manifest) != expected_top:
        raise DemoScenarioError("Demo manifest üst alanları exact uyuşmuyor.")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise DemoScenarioError("Demo manifest schema version uyuşmuyor.")
    if manifest["generation_protocol_version"] != GENERATION_PROTOCOL_VERSION:
        raise DemoScenarioError("Demo generation protocol version uyuşmuyor.")
    if manifest["canonical_ordering"] != CANONICAL_ORDERING:
        raise DemoScenarioError("Demo canonical ordering uyuşmuyor.")
    if manifest["minimum_history_windows"] != MINIMUM_HISTORY_WINDOWS:
        raise DemoScenarioError("Demo minimum history uyuşmuyor.")
    if manifest["duplicate_target_policy"] != DUPLICATE_TARGET_POLICY:
        raise DemoScenarioError("Demo duplicate target policy uyuşmuyor.")
    binding = manifest["source_binding"]
    expected_binding_keys = {
        "offline_replay_config_sha256",
        "offline_replay_run_signature",
        "completion_marker_sha256",
        "full_temporal_predictions_sha256",
        "uncertainty_predictions_sha256",
    }
    if not isinstance(binding, Mapping) or set(binding) != expected_binding_keys:
        raise DemoScenarioError("Demo source binding alanları exact uyuşmuyor.")
    if expected_source_binding is not None and dict(binding) != dict(expected_source_binding):
        raise StaleDemoManifestError("Demo manifest scientific source binding stale.")
    scenarios = manifest["scenarios"]
    if not isinstance(scenarios, list) or len(scenarios) != len(SCENARIO_SPECS):
        raise DemoScenarioError("Demo manifest altı scenario içermelidir.")
    ids: list[str] = []
    targets: list[tuple[str, str, int]] = []
    base_fields = {
        "scenario_id",
        "title",
        "description",
        "visibility",
        "participant_id",
        "outer_fold",
        "public_recording_id",
        "event_number",
        "event_count",
        "recording_relative_seconds",
        "expected_temporal_state",
        "expected_alarm_active",
        "expected_guidance_present",
        "expected_disagreement",
        "analysis_required",
    }
    for row in scenarios:
        if not isinstance(row, Mapping):
            raise DemoScenarioError("Demo scenario satırı sözlük olmalıdır.")
        scenario_id = str(row.get("scenario_id", ""))
        if scenario_id not in SPEC_BY_ID:
            raise DemoScenarioError(f"Bilinmeyen demo scenario ID: {scenario_id}")
        spec = SPEC_BY_ID[scenario_id]
        expected_fields = set(base_fields)
        if spec["visibility"] == "analysis_only":
            expected_fields.add("expected_prediction_match")
        if set(row) != expected_fields:
            raise DemoScenarioError(f"Demo scenario alanları exact uyuşmuyor: {scenario_id}")
        if row["title"] != spec["title"] or row["description"] != spec["description"]:
            raise DemoScenarioError(f"Demo scenario metni uyuşmuyor: {scenario_id}")
        if row["visibility"] != spec["visibility"]:
            raise DemoScenarioError(f"Demo scenario visibility uyuşmuyor: {scenario_id}")
        analysis_required = spec["visibility"] == "analysis_only"
        if row["analysis_required"] is not analysis_required:
            raise DemoScenarioError(f"Demo analysis flag uyuşmuyor: {scenario_id}")
        if analysis_required and row["expected_prediction_match"] is not False:
            raise DemoScenarioError("Analysis limitation match beklentisi false olmalıdır.")
        if not PUBLIC_RECORDING_RE.fullmatch(str(row["public_recording_id"])):
            raise DemoScenarioError("Demo public recording ID opak değildir.")
        if int(row["event_number"]) <= MINIMUM_HISTORY_WINDOWS:
            raise DemoScenarioError("Demo scenario minimum history sağlamıyor.")
        if not 1 <= int(row["event_number"]) <= int(row["event_count"]):
            raise DemoScenarioError("Demo event number recording sınırları dışında.")
        if str(row["expected_temporal_state"]) not in {
            "NORMAL", "WATCH", "SUSTAINED_DISTRACTION", "RECOVERY"
        }:
            raise DemoScenarioError("Demo expected temporal state bilinmiyor.")
        ids.append(scenario_id)
        targets.append(
            (
                str(row["participant_id"]),
                str(row["public_recording_id"]),
                int(row["event_number"]),
            )
        )
    expected_ids = [spec["scenario_id"] for spec in SCENARIO_SPECS]
    if ids != expected_ids or len(ids) != len(set(ids)):
        raise DemoScenarioError("Demo scenario ID sırası/benzersizliği uyuşmuyor.")
    if len(targets) != len(set(targets)):
        raise DemoScenarioError("Duplicate demo hedefi manifestte reddedildi.")
    _walk_payload(manifest)
    base = {key: deepcopy(value) for key, value in manifest.items() if key != "manifest_config_sha256"}
    if manifest["manifest_config_sha256"] != _canonical_hash(base):
        raise DemoScenarioError("Demo manifest config hash uyuşmuyor.")


def resolve_scenario_target(
    catalog: ReplayCatalog,
    scenario: Mapping[str, Any],
    *,
    analysis_mode: bool,
) -> ResolvedScenario:
    """Resolve one manifest row and revalidate authoritative event metadata."""
    if bool(scenario["analysis_required"]) and not analysis_mode:
        raise DemoScenarioError("Analysis-only demo scenario public erişime kapalıdır.")
    participant = str(scenario["participant_id"])
    public_id = str(scenario["public_recording_id"])
    options = catalog.recording_options(participant)
    matches = [option for option in options if option.public_id == public_id]
    if len(matches) != 1:
        raise StaleDemoManifestError("Demo public recording hedefi bulunamadı.")
    option = matches[0]
    recording = catalog.recording(option.canonical_id)
    index = int(scenario["event_number"]) - 1
    if len(recording.events) != int(scenario["event_count"]) or not 0 <= index < len(recording.events):
        raise StaleDemoManifestError("Demo recording/event kapsamı stale.")
    public = recording.events[index].as_dict(analysis_mode=False)
    checks = {
        "outer_fold": int(recording.outer_fold),
        "recording_relative_seconds": float(public["start_seconds"]),
        "expected_temporal_state": str(public["temporal_state"]),
        "expected_alarm_active": bool(public["temporal_alarm_active"]),
        "expected_guidance_present": bool(public["learning_guidance"]),
        "expected_disagreement": bool(public["model_disagreement"]),
    }
    for key, actual in checks.items():
        expected = scenario[key]
        if isinstance(actual, float):
            equal = abs(actual - float(expected)) <= 1e-12
        else:
            equal = actual == expected
        if not equal:
            raise StaleDemoManifestError(f"Demo authoritative alanı stale: {key}")
    scenario_id = str(scenario["scenario_id"])
    prior_sustained = any(
        str(event.data["temporal_state"]) == "SUSTAINED_DISTRACTION"
        for event in recording.events[:index]
    )
    analysis = (
        recording.events[index].as_dict(analysis_mode=True)
        if bool(scenario["analysis_required"])
        else None
    )
    if not _is_eligible(
        scenario_id,
        public,
        analysis_event=analysis,
        has_prior_sustained=prior_sustained,
    ):
        raise StaleDemoManifestError("Demo scenario eligibility artık sağlanmıyor.")
    return ResolvedScenario(
        scenario=deepcopy(dict(scenario)),
        recording=recording,
        canonical_recording_id=option.canonical_id,
        cursor_index=index,
        experiment_id=int(public["experiment_id"]),
    )


def verify_manifest_against_catalog(
    manifest: Mapping[str, Any],
    catalog: ReplayCatalog,
    source_binding: Mapping[str, str],
    *,
    require_reproducible: bool = True,
) -> dict[str, int]:
    """Validate every target and optionally regenerate canonical-first output."""
    validate_manifest_structure(manifest, expected_source_binding=source_binding)
    for row in manifest["scenarios"]:
        resolve_scenario_target(
            catalog,
            row,
            analysis_mode=bool(row["analysis_required"]),
        )
    if not require_reproducible:
        return {}
    regenerated, eligibility = generate_demo_manifest(catalog, source_binding)
    if dict(manifest) != regenerated:
        raise StaleDemoManifestError(
            "Demo manifest canonical-first seçimle yeniden üretilemiyor."
        )
    return eligibility


def load_demo_manifest(
    path: str | Path,
    *,
    catalog: ReplayCatalog,
    source_binding: Mapping[str, str],
    require_reproducible: bool = True,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Load YAML without leaking paths, then validate binding and targets."""
    source = Path(path)
    if not source.is_file():
        raise DemoScenarioError("Demo scenario manifest bulunamadı.")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DemoScenarioError("Demo scenario manifest sözlük olmalıdır.")
    eligibility = verify_manifest_against_catalog(
        payload,
        catalog,
        source_binding,
        require_reproducible=require_reproducible,
    )
    return payload, eligibility


def visible_scenarios(
    manifest: Mapping[str, Any], *, analysis_mode: bool
) -> tuple[dict[str, Any], ...]:
    """Return deep-copied rows without leaking analysis-only metadata publicly."""
    validate_manifest_structure(manifest)
    return tuple(
        deepcopy(dict(row))
        for row in manifest["scenarios"]
        if analysis_mode or row["visibility"] == "public"
    )


def normalize_scenario_selection(
    manifest: Mapping[str, Any] | None,
    selected_id: str | None,
    *,
    analysis_mode: bool,
) -> str:
    """Fail closed to free selection for stale, hidden, or unknown session state."""
    if manifest is None or not selected_id or selected_id == FREE_SELECTION_ID:
        return FREE_SELECTION_ID
    allowed = {
        row["scenario_id"]
        for row in visible_scenarios(manifest, analysis_mode=analysis_mode)
    }
    return selected_id if selected_id in allowed else FREE_SELECTION_ID


def scenario_by_id(
    manifest: Mapping[str, Any],
    scenario_id: str,
    *,
    analysis_mode: bool,
) -> dict[str, Any]:
    """Resolve only an ID that is visible in the current security mode."""
    normalized = normalize_scenario_selection(
        manifest, scenario_id, analysis_mode=analysis_mode
    )
    if normalized == FREE_SELECTION_ID:
        raise DemoScenarioError("Demo scenario doğrudan erişime kapalı veya bilinmiyor.")
    return next(
        row
        for row in visible_scenarios(manifest, analysis_mode=analysis_mode)
        if row["scenario_id"] == normalized
    )


def apply_resolved_scenario(
    controller: ReplayController,
    resolved: ResolvedScenario,
) -> None:
    """Stop playback and seek exactly once without changing scientific fields."""
    if controller.recording.recording_id != resolved.canonical_recording_id:
        controller.replace_recording(resolved.recording)
    else:
        controller.pause()
    controller.seek(resolved.cursor_index)


def atomic_write_manifest(path: str | Path, payload: bytes) -> None:
    """Write one manifest with flush/fsync and same-directory atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if target.exists():
        raise FileExistsError("Demo manifest hedefi zaten mevcut.")
    if temporary.exists():
        raise DemoScenarioError("Demo manifest temporary dosyası zaten mevcut.")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        if os.name != "nt":
            directory_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def manifest_file_sha256(path: str | Path) -> str:
    return file_sha256(path)


def plan_demo_scenarios(
    catalog: ReplayCatalog,
    source_binding: Mapping[str, str],
) -> dict[str, Any]:
    """Return a write-free deterministic plan suitable for CLI reporting."""
    manifest, eligibility = generate_demo_manifest(catalog, source_binding)
    return {
        "status": "PLAN_VALID",
        "eligibility_counts": eligibility,
        "scenarios": deepcopy(manifest["scenarios"]),
        "manifest_config_sha256": manifest["manifest_config_sha256"],
        "base_model_fit_count": 0,
        "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
        "scientific_recomputation_count": 0,
        "scientific_output_write_count": 0,
    }


def build_demo_manifest_file(
    path: str | Path,
    *,
    catalog: ReplayCatalog,
    source_binding: Mapping[str, str],
) -> dict[str, Any]:
    """Atomically build once or return VERIFIED_EXISTS without touching the file."""
    target = Path(path)
    generated, eligibility = generate_demo_manifest(catalog, source_binding)
    expected_bytes = serialize_manifest(generated)
    if target.exists():
        before_hash = manifest_file_sha256(target)
        before_mtime = target.stat().st_mtime_ns
        loaded, _ = load_demo_manifest(
            target,
            catalog=catalog,
            source_binding=source_binding,
            require_reproducible=True,
        )
        if loaded != generated or target.read_bytes() != expected_bytes:
            raise StaleDemoManifestError(
                "Mevcut demo manifest deterministic serialization ile uyuşmuyor."
            )
        if manifest_file_sha256(target) != before_hash or target.stat().st_mtime_ns != before_mtime:
            raise DemoScenarioError("Mevcut demo manifest doğrulama sırasında değişti.")
        return {
            "status": "VERIFIED_EXISTS",
            "manifest_sha256": before_hash,
            "manifest_mtime_ns": before_mtime,
            "manifest_config_sha256": generated["manifest_config_sha256"],
            "eligibility_counts": eligibility,
            "write_count": 0,
        }
    atomic_write_manifest(target, expected_bytes)
    loaded, _ = load_demo_manifest(
        target,
        catalog=catalog,
        source_binding=source_binding,
        require_reproducible=True,
    )
    if loaded != generated or target.read_bytes() != expected_bytes:
        raise DemoScenarioError("Yazılan demo manifest doğrulaması başarısız.")
    return {
        "status": "DEMO_SCENARIOS_BUILT",
        "manifest_sha256": manifest_file_sha256(target),
        "manifest_mtime_ns": target.stat().st_mtime_ns,
        "manifest_config_sha256": generated["manifest_config_sha256"],
        "eligibility_counts": eligibility,
        "write_count": 1,
    }


def verify_demo_manifest_file(
    path: str | Path,
    *,
    catalog: ReplayCatalog,
    source_binding: Mapping[str, str],
) -> dict[str, Any]:
    """Verify exact reproducibility without modifying bytes or mtime."""
    target = Path(path)
    before_hash = manifest_file_sha256(target)
    before_mtime = target.stat().st_mtime_ns
    loaded, eligibility = load_demo_manifest(
        target,
        catalog=catalog,
        source_binding=source_binding,
        require_reproducible=True,
    )
    if target.read_bytes() != serialize_manifest(loaded):
        raise StaleDemoManifestError(
            "Demo manifest deterministic YAML serialization ile uyuşmuyor."
        )
    after_hash = manifest_file_sha256(target)
    after_mtime = target.stat().st_mtime_ns
    if after_hash != before_hash or after_mtime != before_mtime:
        raise DemoScenarioError("Demo manifest verify sırasında değişti.")
    return {
        "status": "DEMO_SCENARIOS_VERIFIED",
        "manifest_sha256": after_hash,
        "manifest_mtime_ns": after_mtime,
        "manifest_config_sha256": loaded["manifest_config_sha256"],
        "eligibility_counts": eligibility,
        "write_count": 0,
    }
