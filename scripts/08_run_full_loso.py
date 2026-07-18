"""Tam nested LOSO için plan, tek-fold ve onaylı full-run komut yüzeyi."""

from __future__ import annotations

import argparse
import json
import sys
from time import perf_counter

from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, SignatureMismatchError
from bbbd_eeg.full_nested_evaluation import (
    finalize_full_loso,
    run_outer_fold,
    validate_execution_plan,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Atomic and resumable full nested LOSO runner.")
    parser.add_argument("--config", default="configs/default.yaml")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--validate-plan", action="store_true")
    modes.add_argument("--fold", type=int)
    modes.add_argument("--all", action="store_true")
    parser.add_argument("--confirm-fold-run", action="store_true")
    parser.add_argument("--confirm-full-loso", action="store_true")
    return parser


def validate_cli_args(args: argparse.Namespace) -> None:
    if args.fold is not None:
        if not 0 <= args.fold <= 57:
            raise ValueError("--fold 0–57 aralığında olmalıdır.")
        if not args.confirm_fold_run:
            raise ValueError("--fold çalıştırmak için --confirm-fold-run gereklidir.")
    if args.all and not args.confirm_full_loso:
        raise ValueError("--all çalıştırmak için --confirm-full-loso gereklidir.")
    if args.validate_plan and (args.confirm_fold_run or args.confirm_full_loso):
        raise ValueError("Plan doğrulama confirmation bayrağı kabul etmez.")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_cli_args(args)
        config = load_config(args.config)
        full_settings = config["full_loso"]
        nested_settings = config["nested_benchmark"]
        if args.validate_plan:
            result = validate_execution_plan(full_settings, nested_settings)
        elif args.fold is not None:
            result = run_outer_fold(args.fold, full_settings, nested_settings)
        else:
            full_started = perf_counter()
            plan = validate_execution_plan(full_settings, nested_settings)
            if not plan["sufficient_disk_for_all"]:
                raise RuntimeError("FULL_LOSO_DISK_INSUFFICIENT: güvenli disk alanı yetersiz")
            fold_results = []
            for fold in range(58):
                fold_result = run_outer_fold(fold, full_settings, nested_settings)
                fold_results.append({
                    "outer_fold": fold,
                    "completed_fold_count": fold + 1,
                    "total_fold_count": 58,
                    "test_participant_key": fold_result["test_participant_key"],
                    "status": fold_result["status"],
                    "model_fit_count": fold_result["model_fit_count"],
                    "convergence_warning_count": fold_result["convergence_warning_count"],
                    "elapsed_seconds": perf_counter() - full_started,
                })
                fold_results[-1]["estimated_remaining_seconds"] = (
                    fold_results[-1]["elapsed_seconds"] / (fold + 1) * (57 - fold)
                )
                print(json.dumps(fold_results[-1], sort_keys=True), flush=True)
            finalization = finalize_full_loso(
                full_settings, nested_settings, config["evaluation_protocol"]
            )
            result = {
                "status": "FULL_LOSO_COMPLETE",
                "fold_results": fold_results,
                "completed_fold_count": sum(
                    row["status"] == "COMPLETED" for row in fold_results
                ),
                "reused_fold_count": sum(
                    row["status"] == "VERIFIED_EXISTS" for row in fold_results
                ),
                "total_model_fit_count": sum(
                    row["model_fit_count"] for row in fold_results
                ),
                "total_convergence_warning_count": sum(
                    row["convergence_warning_count"] for row in fold_results
                ),
                "elapsed_seconds": perf_counter() - full_started,
                "finalization": finalization,
            }
    except (
        OSError, KeyError, TypeError, ValueError, RuntimeError,
        CorruptCheckpointError, SignatureMismatchError,
    ) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
