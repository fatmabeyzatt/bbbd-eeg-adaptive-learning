"""Plan, build, or verify deterministic offline replay demo scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from bbbd_eeg.config import load_config
from bbbd_eeg.replay_demo import (
    DemoScenarioError,
    build_demo_manifest_file,
    build_source_binding,
    plan_demo_scenarios,
    verify_demo_manifest_file,
)
from bbbd_eeg.replay_ui import load_verified_catalog


DEFAULT_MANIFEST = "configs/replay_demo_scenarios.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic offline replay demo scenario preparation."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--plan", action="store_true")
    actions.add_argument("--build", action="store_true")
    actions.add_argument("--verify", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    return parser


def run_action(
    action: str,
    *,
    manifest_path: str,
    catalog: Any,
    source_binding: dict[str, str],
    confirm: bool = False,
) -> dict[str, Any]:
    """Run one CLI action; injectable catalog keeps unit tests network/data-free."""
    if action == "plan":
        return plan_demo_scenarios(catalog, source_binding)
    if action == "build":
        if not confirm:
            raise DemoScenarioError("Build için açık --confirm zorunludur.")
        return build_demo_manifest_file(
            manifest_path,
            catalog=catalog,
            source_binding=source_binding,
        )
    if action == "verify":
        return verify_demo_manifest_file(
            manifest_path,
            catalog=catalog,
            source_binding=source_binding,
        )
    raise DemoScenarioError(f"Bilinmeyen demo action: {action}")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    if args.confirm and not args.build:
        parser.error("--confirm yalnız --build ile kullanılabilir.")
    action = "plan" if args.plan else "build" if args.build else "verify"
    try:
        config = load_config(args.config)
        catalog = load_verified_catalog(args.config)
        binding = build_source_binding(config, catalog)
        result = run_action(
            action,
            manifest_path=args.manifest,
            catalog=catalog,
            source_binding=binding,
            confirm=args.confirm,
        )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        if result["status"] == "DEMO_SCENARIOS_VERIFIED":
            print("DEMO_SCENARIOS_VERIFIED")
        elif result["status"] == "VERIFIED_EXISTS":
            print("VERIFIED_EXISTS")
        return 0
    except (OSError, KeyError, TypeError, ValueError, DemoScenarioError) as error:
        parser.exit(1, f"HATA: {type(error).__name__}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
