"""Plan or run the participant-paired temporal trade-off bootstrap."""

from __future__ import annotations

import argparse
import json
import sys

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, SignatureMismatchError
from bbbd_eeg.temporal_bootstrap import (
    run_temporal_bootstrap,
    validate_temporal_bootstrap_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Participant-paired bootstrap for full temporal trade-offs."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--confirm-analysis", action="store_true")
    return parser


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        result = (
            validate_temporal_bootstrap_plan(config)
            if args.plan
            else run_temporal_bootstrap(config, confirmed=True)
        )
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        CorruptCheckpointError,
        SignatureMismatchError,
    ) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
