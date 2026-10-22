"""Validate or run the resumable 58-fold group-disjoint soft-voting evaluation."""

from __future__ import annotations

import argparse
import json
import sys

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    SignatureMismatchError,
)
from bbbd_eeg.full_soft_voting import (
    run_full_soft_voting,
    validate_full_soft_voting_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stored-OOF 58-fold group-disjoint soft-voting evaluation."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--confirm-full-run", action="store_true")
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
            validate_full_soft_voting_plan(config)
            if args.plan
            else run_full_soft_voting(config, confirmed=True)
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
