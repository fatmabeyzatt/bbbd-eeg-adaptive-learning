"""Validate or run the two-fold group-disjoint calibration engineering pilot."""

from __future__ import annotations

import argparse
import json
import sys

from bbbd_eeg.calibration_pilot import (
    run_calibration_pilot,
    validate_calibration_plan,
)
from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    SignatureMismatchError,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stored-OOF, group-disjoint probability calibration pilot."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--validate-plan", action="store_true")
    modes.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--confirm-pilot", action="store_true")
    return parser


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.validate_plan:
            if args.confirm_pilot:
                raise ValueError("Plan doğrulaması confirmation bayrağı kabul etmez.")
            result = validate_calibration_plan(config)
        else:
            result = run_calibration_pilot(
                config, list(args.folds), confirmed=bool(args.confirm_pilot)
            )
    except (
        OSError, KeyError, TypeError, ValueError, RuntimeError,
        CorruptCheckpointError, SignatureMismatchError,
    ) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
