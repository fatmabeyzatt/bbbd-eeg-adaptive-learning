"""Plan, build, or verify the small replay subset used by the hosted online demo."""

from __future__ import annotations

import argparse
import json
import sys

from bbbd_eeg.demo_bundle import (
    DEFAULT_BUNDLE_DIR,
    DemoBundleError,
    build_demo_bundle,
    verify_demo_bundle,
    verify_demo_bundle_against_sources,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--bundle-dir", default=str(DEFAULT_BUNDLE_DIR))
    parser.add_argument("--demo-config", default="configs/replay_demo_scenarios.yaml")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build", action="store_true",
                       help="Tam doğrulanmış kaynaklardan paketi bir kez üret (yoksa).")
    modes.add_argument("--verify", action="store_true",
                       help="Repodaki paketi tam çıktılar olmadan doğrula.")
    modes.add_argument("--verify-sources", action="store_true",
                       help="Paketi tam kaynaklardan bayt bayt yeniden üretip karşılaştır.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.build:
            result = build_demo_bundle(args.config, bundle_dir=args.bundle_dir,
                                       scenario_manifest_path=args.demo_config)
        elif args.verify:
            result = verify_demo_bundle(args.bundle_dir)
        else:
            result = verify_demo_bundle_against_sources(
                args.config, bundle_dir=args.bundle_dir, scenario_manifest_path=args.demo_config
            )
    except (OSError, KeyError, ValueError, RuntimeError, DemoBundleError) as error:
        parser.exit(1, f"HATA: {type(error).__name__}: {error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
