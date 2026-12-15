"""Validate or launch the local Streamlit offline attention replay UI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import file_sha256
from bbbd_eeg.replay_demo import (
    build_source_binding,
    load_demo_manifest,
    visible_scenarios,
)
from bbbd_eeg.replay_ui import (
    EXPECTED_REPLAY_CONFIG_SHA256,
    EXPECTED_REPLAY_RUN_SIGNATURE,
    ReplayController,
    benchmark_catalog_loading,
    build_chart_model,
    build_event_view_model,
    find_sustained_manual_target,
    load_replay_ui_config,
    load_verified_catalog,
    source_cache_identity,
)


EXPECTED_COMPLETION_SHA256 = (
    "999141b29118d497dbc9e939c0b107e74c9b1c9c5323974ad7c62c4791750d18"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verified offline attention replay UI launcher."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ui-config", default="configs/replay_ui.yaml")
    parser.add_argument(
        "--demo-config", default="configs/replay_demo_scenarios.yaml"
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Kaynakları ve label-safe view-model'i server başlatmadan doğrula.",
    )
    return parser


def _contains_forbidden_public_label(payload: Any) -> bool:
    if isinstance(payload, dict):
        forbidden_keys = {"true_label", "true_label_name", "condition", "analysis"}
        if forbidden_keys.intersection(payload):
            return True
        return any(_contains_forbidden_public_label(value) for value in payload.values())
    if isinstance(payload, (list, tuple)):
        return any(_contains_forbidden_public_label(value) for value in payload)
    return False


def run_headless_check(
    config_path: str,
    ui_config_path: str,
    demo_config_path: str = "configs/replay_demo_scenarios.yaml",
) -> dict[str, Any]:
    """Exercise real verified sources without fitting, writing, or starting Streamlit."""
    config = load_config(config_path)
    ui_settings = load_replay_ui_config(ui_config_path)
    source_before = source_cache_identity(config)
    performance = benchmark_catalog_loading(config_path, ui_config_path)
    catalog = load_verified_catalog(config_path)
    if catalog.config_sha256 != EXPECTED_REPLAY_CONFIG_SHA256:
        raise RuntimeError("Offline replay config hash korunmadı.")
    if catalog.run_signature != EXPECTED_REPLAY_RUN_SIGNATURE:
        raise RuntimeError("Offline replay run signature korunmadı.")
    if catalog.participant_count != 58 or catalog.recording_count != 588:
        raise RuntimeError("Replay UI canonical participant/recording kapsamı geçersiz.")

    checked: list[dict[str, Any]] = []
    for fold in (0, 30):
        participants = catalog.participants_for_fold(fold)
        if len(participants) != 1:
            raise RuntimeError(f"Fold {fold} test participant kapsamı geçersiz.")
        participant = participants[0]
        option = catalog.recording_options(participant)[0]
        recording = catalog.recording(option.canonical_id)
        public_controller = ReplayController(recording, analysis_mode=False)
        analysis_controller = ReplayController(recording, analysis_mode=True)
        public_view = build_event_view_model(
            public_controller.snapshot(), analysis_mode=False, theme=ui_settings["theme"]
        )
        analysis_view = build_event_view_model(
            analysis_controller.snapshot(), analysis_mode=True, theme=ui_settings["theme"]
        )
        public_chart = build_chart_model(
            recording, 0, analysis_mode=False,
            history_seconds=float(ui_settings["chart_history_seconds"]),
        )
        if _contains_forbidden_public_label(public_view):
            raise RuntimeError("Public UI view-model ground-truth alanı içeriyor.")
        if "ground_truth" in public_chart["series"].columns:
            raise RuntimeError("Public UI chart ground-truth içeriyor.")
        for section in ("state", "probabilities", "uncertainty", "guidance"):
            if public_view[section] != analysis_view[section]:
                raise RuntimeError("Analysis mode tahmin/state/guidance sonucunu değiştirdi.")
        if "ses-" in public_view["identity"]["recording_id"]:
            raise RuntimeError("Public recording ID canonical session bilgisi sızdırıyor.")
        checked.append({
            "outer_fold": fold,
            "participant_id": participant,
            "public_recording_id": option.public_id,
            "event_count": len(recording.events),
        })

    marker_path = Path(config["offline_replay"]["completion_marker"])
    marker_hash = file_sha256(marker_path)
    if marker_hash != EXPECTED_COMPLETION_SHA256:
        raise RuntimeError("Offline replay completion marker hash değişti.")
    source_after = source_cache_identity(config)
    if source_before != source_after:
        raise RuntimeError("Bilimsel replay source hash/mtime identity değişti.")
    sustained_target = find_sustained_manual_target(
        catalog,
        theme=ui_settings["theme"],
    )
    demo_binding = build_source_binding(config, catalog)
    demo_manifest, demo_eligibility = load_demo_manifest(
        demo_config_path,
        catalog=catalog,
        source_binding=demo_binding,
        require_reproducible=True,
    )
    public_scenarios = visible_scenarios(demo_manifest, analysis_mode=False)
    analysis_scenarios = visible_scenarios(demo_manifest, analysis_mode=True)
    if len(public_scenarios) != 5 or len(analysis_scenarios) != 6:
        raise RuntimeError("Demo scenario public/analysis görünürlüğü geçersiz.")
    if _contains_forbidden_public_label(public_scenarios):
        raise RuntimeError("Public demo scenario listesi label alanı içeriyor.")
    return {
        "status": "UI_CHECK_OK",
        "participant_count": catalog.participant_count,
        "recording_count": catalog.recording_count,
        "canonical_row_count": catalog.row_count,
        "checked_recordings": checked,
        "sustained_manual_target": sustained_target,
        "demo_scenario_count": len(analysis_scenarios),
        "public_demo_scenario_count": len(public_scenarios),
        "demo_manifest_config_sha256": demo_manifest["manifest_config_sha256"],
        "demo_manifest_sha256": file_sha256(demo_config_path),
        "demo_eligibility_counts": demo_eligibility,
        "analysis_mode_default": ui_settings["analysis_mode_default"],
        "config_sha256": catalog.config_sha256,
        "run_signature": catalog.run_signature,
        "completion_marker_sha256": marker_hash,
        "performance": performance,
        "base_model_fit_count": 0,
        "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
        "recomputation_count": 0,
        "source_hash_mtime_change_count": 0,
        "output_write_count": 0,
    }


def launch_streamlit(
    config_path: str,
    ui_config_path: str,
    demo_config_path: str,
) -> int:
    """Start localhost-only Streamlit in-process, without a shell or orphan child."""
    from streamlit.web import cli as streamlit_cli

    settings = load_replay_ui_config(ui_config_path)
    project_root = Path(__file__).resolve().parents[1]
    app_path = project_root / "app" / "offline_replay_app.py"
    host = str(settings["host"])
    port = int(settings["port"])
    arguments = [
        "run",
        str(app_path),
        "--server.address",
        host,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    os.environ["BBBD_CONFIG_PATH"] = str(Path(config_path))
    os.environ["BBBD_REPLAY_UI_CONFIG"] = str(Path(ui_config_path))
    os.environ["BBBD_REPLAY_DEMO_CONFIG"] = str(Path(demo_config_path))
    print(f"Offline replay UI: http://{host}:{port}")
    previous_directory = Path.cwd()
    try:
        os.chdir(project_root)
        result = streamlit_cli.main(
            args=arguments,
            prog_name="streamlit",
            standalone_mode=False,
        )
        return int(result or 0)
    except KeyboardInterrupt:
        print("\nOffline replay UI kapatılıyor…")
        return 130
    finally:
        os.chdir(previous_directory)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.check:
            result = run_headless_check(
                args.config, args.ui_config, args.demo_config
            )
            print(json.dumps(result, ensure_ascii=False, sort_keys=True))
            return 0
        return launch_streamlit(args.config, args.ui_config, args.demo_config)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"HATA: {type(error).__name__}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
