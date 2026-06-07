from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import csv
from pathlib import Path
from typing import Any

import numpy as np

from .config import write_json


def inspect_data(data_dir: Path) -> None:
    summary: dict[str, Any] = {"data_dir": str(data_dir), "sources": {}}
    for metadata_path in sorted(data_dir.glob("*/metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        source_id = metadata["source_id"]
        source_summary: dict[str, Any] = dict(metadata)
        shard_shapes: dict[str, dict[str, Any]] = {}
        for split in ("train", "val", "test"):
            shard = metadata_path.parent / f"{split}.npz"
            if not shard.exists():
                continue
            payload = np.load(shard)
            shard_shapes[split] = {
                "x_shape": list(payload["x"].shape),
                "y_shape": list(payload["y"].shape),
                "classes_present": sorted(np.unique(payload["y"]).astype(int).tolist()),
            }
        source_summary["shards"] = shard_shapes
        summary["sources"][source_id] = source_summary
    if not summary["sources"]:
        raise FileNotFoundError(f"no prepared source metadata found under {data_dir}")
    print(json.dumps(summary, indent=2, sort_keys=True))


def validate_prepared_data(
    data_dir: Path,
    source_config: Path | None = None,
    expected_fraction: float | None = None,
    fraction_tolerance: float = 0.015,
    min_sources: int = 1,
    require_real: bool = True,
    require_nonempty_splits: bool = True,
    output: Path | None = None,
) -> None:
    specs = {}
    if source_config is not None and source_config.exists():
        from .data_sources import load_source_specs

        specs = load_source_specs(source_config)

    metadata_paths = sorted(data_dir.glob("*/metadata.json"))
    if len(metadata_paths) < min_sources:
        raise RuntimeError(f"expected at least {min_sources} prepared sources under {data_dir}, found {len(metadata_paths)}")

    result: dict[str, Any] = {
        "data_dir": str(data_dir),
        "ok": True,
        "expected_fraction": expected_fraction,
        "fraction_tolerance": fraction_tolerance,
        "sources": {},
    }
    dataset_metadata_path = data_dir / "dataset_metadata.json"
    if dataset_metadata_path.exists():
        result["dataset_metadata"] = json.loads(dataset_metadata_path.read_text(encoding="utf-8"))

    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        source_id = str(metadata["source_id"])
        spec = specs.get(source_id)
        real_capture = metadata.get("real_capture", spec.real_capture if spec else None)
        if require_real and real_capture is not True:
            raise RuntimeError(f"{source_id} is not proven real_capture=true")
        if not metadata.get("doi"):
            raise RuntimeError(f"{source_id} metadata is missing DOI")
        if not metadata.get("license"):
            raise RuntimeError(f"{source_id} metadata is missing license")
        if int(metadata.get("num_samples", 0)) <= 0:
            raise RuntimeError(f"{source_id} has no prepared samples")

        requested_fraction = metadata.get("requested_fraction")
        actual_fraction = metadata.get("actual_fraction", metadata.get("actual_file_fraction"))
        if expected_fraction is not None:
            if requested_fraction is None:
                raise RuntimeError(f"{source_id} metadata is missing requested_fraction")
            if abs(float(requested_fraction) - expected_fraction) > 1e-9:
                raise RuntimeError(
                    f"{source_id} requested_fraction={requested_fraction} does not match expected {expected_fraction}"
                )
            if actual_fraction is None:
                raise RuntimeError(f"{source_id} metadata is missing actual fraction")
            if abs(float(actual_fraction) - expected_fraction) > fraction_tolerance:
                raise RuntimeError(
                    f"{source_id} actual fraction {actual_fraction} is outside "
                    f"{expected_fraction} +/- {fraction_tolerance}"
                )

        label_names = metadata.get("label_names", [])
        if len(label_names) != int(metadata.get("num_classes", -1)):
            raise RuntimeError(f"{source_id} label_names count does not match num_classes")

        split_counts = metadata.get("splits", {})
        split_result: dict[str, Any] = {}
        for split in ("train", "val", "test"):
            expected_count = int(split_counts.get(split, 0))
            if require_nonempty_splits and expected_count <= 0:
                raise RuntimeError(f"{source_id}/{split} is empty")
            shard_path = metadata_path.parent / f"{split}.npz"
            if not shard_path.exists():
                raise FileNotFoundError(shard_path)
            payload = np.load(shard_path)
            x = payload["x"]
            y = payload["y"]
            if x.ndim != 3 or x.shape[1] != 2:
                raise RuntimeError(f"{shard_path} must have shape [N, 2, frame_length], got {x.shape}")
            if int(x.shape[2]) != int(metadata["frame_length"]):
                raise RuntimeError(f"{shard_path} frame length mismatch: {x.shape[2]} != {metadata['frame_length']}")
            if len(y) != x.shape[0]:
                raise RuntimeError(f"{shard_path} has mismatched x/y lengths: {x.shape[0]} != {len(y)}")
            if len(y) != expected_count:
                raise RuntimeError(f"{shard_path} row count {len(y)} does not match metadata {expected_count}")
            sample = x[: min(64, len(x))]
            if len(sample) and not np.isfinite(sample).all():
                raise RuntimeError(f"{shard_path} contains non-finite values in sampled rows")
            split_result[split] = {
                "x_shape": list(x.shape),
                "y_shape": list(y.shape),
                "classes_present": sorted(np.unique(y).astype(int).tolist()) if len(y) else [],
            }

        result["sources"][source_id] = {
            "real_capture": real_capture,
            "doi": metadata.get("doi"),
            "license": metadata.get("license"),
            "requested_fraction": requested_fraction,
            "actual_fraction": actual_fraction,
            "num_samples": metadata.get("num_samples"),
            "num_classes": metadata.get("num_classes"),
            "splits": split_counts,
            "shards": split_result,
        }

    if output is not None:
        write_json(output, result)
    print(json.dumps(result, indent=2, sort_keys=True))


def write_env_report(output_path: Path) -> None:
    payload: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {},
        "cuda": {"available": False},
    }
    for package in ["torch", "lightning", "numpy", "pandas", "scikit-learn", "scipy", "h5py", "torchmetrics"]:
        try:
            payload["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            payload["packages"][package] = None
    try:
        import torch
    except ImportError:
        pass
    else:
        payload["cuda"]["available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            payload["cuda"]["device_count"] = device_count
            payload["cuda"]["devices"] = []
            for idx in range(device_count):
                props = torch.cuda.get_device_properties(idx)
                payload["cuda"]["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / 1024**3, 3),
                        "major": props.major,
                        "minor": props.minor,
                    }
                )
            payload["cuda"]["matmul_precision"] = torch.get_float32_matmul_precision()
    write_json(output_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


def collect_results(outputs_dir: Path, output_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(outputs_dir.glob("*/metrics/paper_metrics_summary.json")):
        run_dir = metrics_path.parent.parent
        summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        manifest_path = run_dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        config = manifest.get("config", {})
        model_cfg = config.get("model", {})
        data_cfg = config.get("data", {})
        sources = manifest.get("sources", {})
        for source_id, metrics in summary.items():
            source_meta = sources.get(source_id, {})
            rows.append(
                {
                    "run": run_dir.name,
                    "model": model_cfg.get("name", ""),
                    "source_id": source_id,
                    "doi": source_meta.get("doi", ""),
                    "real_capture": source_meta.get("real_capture", ""),
                    "requested_fraction": source_meta.get("requested_fraction", ""),
                    "actual_fraction": source_meta.get("actual_fraction", source_meta.get("actual_file_fraction", "")),
                    "frame_length": source_meta.get("frame_length", data_cfg.get("frame_length", "")),
                    "num_classes": source_meta.get("num_classes", ""),
                    "train_samples": source_meta.get("splits", {}).get("train", ""),
                    "val_samples": source_meta.get("splits", {}).get("val", ""),
                    "test_samples": source_meta.get("splits", {}).get("test", ""),
                    "batch_size": data_cfg.get("batch_size", ""),
                    "test_accuracy": metrics.get("accuracy", ""),
                    "macro_f1": metrics.get("macro_f1", ""),
                    "weighted_f1": metrics.get("weighted_f1", ""),
                    "support": metrics.get("support", ""),
                    "total_parameters": manifest.get("model", {}).get("total_parameters", ""),
                }
            )
    if not rows:
        raise FileNotFoundError(f"no paper_metrics_summary.json files found under {outputs_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {output_path}")


def verify_results(
    output_dir: Path,
    require_cuda: bool = False,
    require_l4: bool = False,
    batch_tuning: Path | None = None,
) -> None:
    metrics_dir = output_dir / "metrics"
    required_paths = [
        output_dir / "run_manifest.json",
        metrics_dir / "metrics.csv",
        metrics_dir / "metrics.json",
        metrics_dir / "paper_metrics_summary.json",
        metrics_dir / "classification_report.csv",
        metrics_dir / "predictions.csv",
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required result artifacts: " + ", ".join(missing))

    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if require_cuda and not bool(manifest.get("cuda_available", False)):
        raise RuntimeError("run_manifest.json does not confirm CUDA availability")
    gpu_name = str(manifest.get("gpu", {}).get("name", ""))
    if require_l4 and "L4" not in gpu_name:
        raise RuntimeError(f"expected an NVIDIA L4 GPU in run_manifest.json, found: {gpu_name or 'unknown'}")
    trained_batch_size = int(manifest.get("config", {}).get("data", {}).get("batch_size", 0))
    if batch_tuning is not None:
        tuning = json.loads(batch_tuning.read_text(encoding="utf-8"))
        recommended = tuning.get("recommended_batch_size")
        if not recommended:
            raise RuntimeError(f"{batch_tuning} does not contain a recommended_batch_size")
        if int(recommended) != trained_batch_size:
            raise RuntimeError(
                f"trained batch_size={trained_batch_size} does not match tuned recommendation {recommended}"
            )

    paper_summary = json.loads((metrics_dir / "paper_metrics_summary.json").read_text(encoding="utf-8"))
    if not isinstance(paper_summary, dict) or not paper_summary:
        raise RuntimeError("paper_metrics_summary.json is empty")
    for source_id, metrics in paper_summary.items():
        if not isinstance(metrics, dict):
            raise RuntimeError(f"paper summary for {source_id} is not an object")
        for key in ("accuracy", "macro_f1", "weighted_f1"):
            value = metrics.get(key)
            if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                raise RuntimeError(f"{source_id}.{key} must be numeric in [0, 1]")
        support = metrics.get("support")
        if not isinstance(support, int) or support <= 0:
            raise RuntimeError(f"{source_id}.support must be a positive integer")

    with (metrics_dir / "predictions.csv").open(newline="", encoding="utf-8") as f:
        prediction_rows = sum(1 for _ in csv.DictReader(f))
    if prediction_rows <= 0:
        raise RuntimeError("predictions.csv has no prediction rows")

    confusion_paths = sorted(metrics_dir.glob("confusion_matrix_*.csv"))
    if not confusion_paths:
        raise FileNotFoundError(f"no confusion_matrix_<source>.csv files found under {metrics_dir}")

    result = {
        "output_dir": str(output_dir),
        "sources": sorted(paper_summary),
        "prediction_rows": prediction_rows,
        "confusion_matrices": [path.name for path in confusion_paths],
        "cuda_available": bool(manifest.get("cuda_available", False)),
        "gpu": manifest.get("gpu", {}),
        "trained_batch_size": trained_batch_size,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
