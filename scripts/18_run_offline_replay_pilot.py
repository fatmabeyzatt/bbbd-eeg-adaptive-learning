"""Plan or run the read-only offline attention replay pilot."""

from __future__ import annotations

import argparse
import json
import sys

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, SignatureMismatchError
from bbbd_eeg.offline_replay import (
    run_offline_replay_pilot,
    validate_offline_replay_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verified outer-output offline attention replay engineering pilot."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--confirm-pilot", action="store_true")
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
            validate_offline_replay_plan(config)
            if args.plan
            else run_offline_replay_pilot(config, confirmed=True)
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
