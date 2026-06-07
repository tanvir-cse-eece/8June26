from __future__ import annotations

import argparse
from pathlib import Path

from .prepare import prepare_sources


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rfml", description="RFML L4 research utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="download and prepare 10% real RF datasets")
    prepare.add_argument("--sources", required=True, help="comma-separated source ids")
    prepare.add_argument("--source-config", default="configs/sources.yaml")
    prepare.add_argument("--raw-dir", default="data/raw")
    prepare.add_argument("--processed-dir", default="data/processed/multisource_10pct")
    prepare.add_argument("--fraction", type=float, default=0.10)
    prepare.add_argument("--frame-length", type=int, default=1024)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--max-rows", type=int, default=None, help="local smoke-test row cap")
    prepare.add_argument("--force-download", action="store_true")
    prepare.add_argument("--skip-download", action="store_true")

    train = sub.add_parser("train", help="train the Lightning model")
    train.add_argument("--config", default="configs/l4_10percent.yaml")
    train.add_argument("--data-dir", default="data/processed/multisource_10pct")
    train.add_argument("--output-dir", default="outputs/l4_10pct")
    train.add_argument("--ckpt", default=None)
    train.add_argument("--batch-size", type=int, default=None, help="override config data.batch_size")
    train.add_argument("--num-workers", type=int, default=None, help="override config data.num_workers")

    test = sub.add_parser("test", help="test a trained checkpoint")
    test.add_argument("--config", default="configs/l4_10percent.yaml")
    test.add_argument("--data-dir", default="data/processed/multisource_10pct")
    test.add_argument("--output-dir", default="outputs/l4_10pct_test")
    test.add_argument("--ckpt", required=True)
    test.add_argument("--batch-size", type=int, default=None, help="override config data.batch_size")
    test.add_argument("--num-workers", type=int, default=None, help="override config data.num_workers")

    probe = sub.add_parser("tune-batch", help="probe the largest stable L4 batch size on real prepared shards")
    probe.add_argument("--config", default="configs/l4_10percent.yaml")
    probe.add_argument("--data-dir", default="data/processed/multisource_10pct")
    probe.add_argument("--output-dir", default="outputs/batch_tune")
    probe.add_argument("--candidates", default="auto", help="comma-separated batch sizes, or `auto`")
    probe.add_argument("--min-batch", type=int, default=512)
    probe.add_argument("--max-batch", type=int, default=65536)
    probe.add_argument("--memory-fraction", type=float, default=0.92)
    probe.add_argument("--no-refine", action="store_true")

    inspect = sub.add_parser("inspect-data", help="print prepared shard metadata and split shapes")
    inspect.add_argument("--data-dir", default="data/processed/multisource_10pct")

    validate_data = sub.add_parser("validate-data", help="validate prepared real-data shards before training")
    validate_data.add_argument("--data-dir", default="data/processed/multisource_10pct")
    validate_data.add_argument("--source-config", default="configs/sources.yaml")
    validate_data.add_argument("--expected-fraction", type=float, default=None)
    validate_data.add_argument("--fraction-tolerance", type=float, default=0.015)
    validate_data.add_argument("--min-sources", type=int, default=1)
    validate_data.add_argument("--allow-non-real", action="store_true")
    validate_data.add_argument("--allow-empty-splits", action="store_true")
    validate_data.add_argument("--output", default=None)

    env = sub.add_parser("env-report", help="write Python/package/CUDA reproducibility metadata")
    env.add_argument("--output", default="outputs/env_report.json")

    collect = sub.add_parser("collect-results", help="collect paper metric summaries from output runs")
    collect.add_argument("--outputs-dir", default="outputs")
    collect.add_argument("--output", default="paper/ablation_results.csv")

    verify = sub.add_parser("verify-results", help="validate exported run and paper metric artifacts")
    verify.add_argument("--output-dir", default="outputs/l4_10pct")
    verify.add_argument("--require-cuda", action="store_true")
    verify.add_argument("--require-l4", action="store_true")
    verify.add_argument("--batch-tuning", default=None)

    preflight = sub.add_parser("preflight", help="validate source metadata, package versions, storage, and optional CUDA")
    preflight.add_argument("--source-config", default="configs/sources.yaml")
    preflight.add_argument("--sources", default="", help="comma-separated source ids; defaults to enabled sources")
    preflight.add_argument("--raw-dir", default="data/raw")
    preflight.add_argument("--output", default="outputs/preflight_report.json")
    preflight.add_argument("--require-cuda", action="store_true")
    preflight.add_argument("--min-free-gb", type=float, default=None)
    preflight.add_argument("--offline", action="store_true", help="skip remote dataset APIs and verify local raw files")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        prepare_sources(
            source_ids=[item.strip() for item in args.sources.split(",") if item.strip()],
            source_config=Path(args.source_config),
            raw_dir=Path(args.raw_dir),
            processed_dir=Path(args.processed_dir),
            fraction=args.fraction,
            frame_length=args.frame_length,
            seed=args.seed,
            max_rows=args.max_rows,
            force_download=args.force_download,
            skip_download=args.skip_download,
        )
    elif args.command == "train":
        from .train import run_train

        run_train(
            Path(args.config),
            Path(args.data_dir),
            Path(args.output_dir),
            ckpt=args.ckpt,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    elif args.command == "test":
        from .train import run_test

        run_test(
            Path(args.config),
            Path(args.data_dir),
            Path(args.output_dir),
            ckpt=args.ckpt,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    elif args.command == "tune-batch":
        from .batch_tuner import tune_batch

        tune_batch(
            config_path=Path(args.config),
            data_dir=Path(args.data_dir),
            output_dir=Path(args.output_dir),
            candidates=[]
            if args.candidates.strip().lower() == "auto"
            else [int(item) for item in args.candidates.split(",") if item.strip()],
            memory_fraction=args.memory_fraction,
            min_batch=args.min_batch,
            max_batch=args.max_batch,
            refine=not args.no_refine,
        )
    elif args.command == "inspect-data":
        from .reporting import inspect_data

        inspect_data(Path(args.data_dir))
    elif args.command == "validate-data":
        from .reporting import validate_prepared_data

        validate_prepared_data(
            data_dir=Path(args.data_dir),
            source_config=Path(args.source_config) if args.source_config else None,
            expected_fraction=args.expected_fraction,
            fraction_tolerance=args.fraction_tolerance,
            min_sources=args.min_sources,
            require_real=not args.allow_non_real,
            require_nonempty_splits=not args.allow_empty_splits,
            output=Path(args.output) if args.output else None,
        )
    elif args.command == "env-report":
        from .reporting import write_env_report

        write_env_report(Path(args.output))
    elif args.command == "collect-results":
        from .reporting import collect_results

        collect_results(Path(args.outputs_dir), Path(args.output))
    elif args.command == "verify-results":
        from .reporting import verify_results

        verify_results(
            Path(args.output_dir),
            require_cuda=args.require_cuda,
            require_l4=args.require_l4,
            batch_tuning=Path(args.batch_tuning) if args.batch_tuning else None,
        )
    elif args.command == "preflight":
        from .preflight import run_preflight

        run_preflight(
            source_config=Path(args.source_config),
            sources=[item.strip() for item in args.sources.split(",") if item.strip()],
            raw_dir=Path(args.raw_dir),
            output=Path(args.output),
            require_cuda=args.require_cuda,
            min_free_gb=args.min_free_gb,
            offline=args.offline,
        )
    else:
        raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
