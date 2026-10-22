"""Plan or run the two-fold group-disjoint temporal attention pilot."""

import argparse
import json

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, SignatureMismatchError
from bbbd_eeg.temporal_pilot import run_temporal_pilot, validate_temporal_plan


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--folds", nargs="+", type=int, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--confirm-pilot", action="store_true")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        result = (
            validate_temporal_plan(config, args.folds)
            if args.plan else run_temporal_pilot(config, args.folds, confirmed=True)
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError,
            CorruptCheckpointError, SignatureMismatchError) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
