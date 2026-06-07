from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .config import write_json
from .data_sources import get_zenodo_record, load_source_specs, md5_file

BLOCKED_LIGHTNING_VERSIONS = {"2.6.2", "2.6.3"}


def run_preflight(
    source_config: Path,
    sources: list[str],
    raw_dir: Path,
    output: Path,
    require_cuda: bool,
    min_free_gb: float | None,
    offline: bool = False,
) -> None:
    specs = load_source_specs(source_config)
    selected = sources or [
        source_id for source_id, spec in specs.items() if bool(spec.payload.get("enabled_by_default", False))
    ]
    report: dict[str, Any] = {
        "ok": True,
        "sources": {},
        "packages": {},
        "storage": {},
        "cuda": {},
        "errors": [],
        "warnings": [],
    }
    _check_packages(report)
    _check_sources(report, specs, selected, raw_dir, offline=offline)
    _check_storage(report, raw_dir, selected, specs, min_free_gb)
    _check_cuda(report, require_cuda)
    if report["errors"]:
        report["ok"] = False
    write_json(output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["ok"]:
        raise SystemExit("preflight failed; see report errors")


def _check_packages(report: dict[str, Any]) -> None:
    for package in ["lightning", "pytorch-lightning", "torch", "numpy", "h5py", "scipy", "scikit-learn"]:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = None
        report["packages"][package] = version
        if package in {"lightning", "pytorch-lightning"} and version in BLOCKED_LIGHTNING_VERSIONS:
            report["errors"].append(f"{package} {version} is blocked due to the 2026 PyPI compromise.")


def _check_sources(
    report: dict[str, Any],
    specs: dict[str, Any],
    selected: list[str],
    raw_dir: Path,
    offline: bool,
) -> None:
    for source_id in selected:
        if source_id not in specs:
            report["errors"].append(f"unknown source id: {source_id}")
            continue
        spec = specs[source_id]
        item: dict[str, Any] = {
            "title": spec.title,
            "kind": spec.kind,
            "parser": spec.parser,
            "doi": spec.payload.get("doi"),
            "real_capture": spec.real_capture,
            "configured_files": spec.files,
        }
        if not spec.real_capture:
            report["warnings"].append(f"{source_id} is not marked real_capture; do not use it in main real-data claims.")
        _check_local_files(item, report, raw_dir, source_id, spec.files, offline=offline)
        if spec.kind == "zenodo" and not offline:
            try:
                record = get_zenodo_record(int(spec.record_id))
            except Exception as exc:
                report["errors"].append(f"{source_id}: cannot read Zenodo record {spec.record_id}: {exc}")
            else:
                available = {file_info["key"]: file_info for file_info in record.get("files", [])}
                item["zenodo_title"] = record.get("title")
                item["available_files"] = sorted(available)
                for file_spec in spec.files:
                    key = file_spec["key"]
                    if key not in available:
                        report["errors"].append(f"{source_id}: missing file {key} in Zenodo record")
        elif spec.kind == "mendeley":
            auth_env = str(spec.payload.get("auth_env", "MENDELEY_ACCESS_TOKEN"))
            item["auth_env"] = auth_env
            item["auth_present"] = bool(os.environ.get(auth_env))
            if not item["auth_present"]:
                report["warnings"].append(
                    f"{source_id}: ${auth_env} is not set. Put files manually under data/raw/{source_id} or set token."
                )
        report["sources"][source_id] = item


def _check_local_files(
    item: dict[str, Any],
    report: dict[str, Any],
    raw_dir: Path,
    source_id: str,
    files: list[dict[str, Any]],
    offline: bool,
) -> None:
    local_files = []
    for file_spec in files:
        key = str(file_spec["key"])
        path = raw_dir / source_id / key
        record: dict[str, Any] = {"key": key, "path": str(path), "exists": path.exists()}
        if path.exists():
            record["size_bytes"] = path.stat().st_size
            checksum = str(file_spec.get("checksum", ""))
            if checksum.startswith("md5:"):
                actual = md5_file(path)
                expected = checksum.split(":", 1)[1]
                record["md5"] = actual
                record["checksum_ok"] = actual.lower() == expected.lower()
                if not record["checksum_ok"]:
                    report["errors"].append(f"{source_id}: checksum mismatch for local file {key}")
        elif offline:
            report["errors"].append(f"{source_id}: offline preflight requires local file {path}")
        local_files.append(record)
    if local_files:
        item["local_files"] = local_files


def _check_storage(
    report: dict[str, Any],
    raw_dir: Path,
    selected: list[str],
    specs: dict[str, Any],
    min_free_gb: float | None,
) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(raw_dir)
    free_gb = usage.free / 1024**3
    configured_bytes = 0
    for source_id in selected:
        spec = specs.get(source_id)
        if spec is None:
            continue
        configured_bytes += sum(int(file_spec.get("size_bytes", 0)) for file_spec in spec.files)
    estimated_required_gb = configured_bytes * 2.2 / 1024**3
    report["storage"] = {
        "path": str(raw_dir),
        "free_gb": round(free_gb, 3),
        "configured_download_gb": round(configured_bytes / 1024**3, 3),
        "estimated_required_with_extract_gb": round(estimated_required_gb, 3),
    }
    floor = min_free_gb if min_free_gb is not None else max(20.0, estimated_required_gb)
    report["storage"]["minimum_expected_free_gb"] = round(floor, 3)
    if free_gb < floor:
        report["errors"].append(
            f"insufficient free space under {raw_dir}: {free_gb:.2f} GB available, {floor:.2f} GB expected"
        )


def _check_cuda(report: dict[str, Any], require_cuda: bool) -> None:
    try:
        import torch
    except ImportError:
        report["cuda"] = {"available": False, "torch_import": False}
        if require_cuda:
            report["errors"].append("torch is not installed; CUDA/L4 cannot be verified")
        return
    available = torch.cuda.is_available()
    report["cuda"] = {"available": bool(available), "device_count": int(torch.cuda.device_count())}
    if available:
        report["cuda"]["devices"] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            report["cuda"]["devices"].append(
                {
                    "index": idx,
                    "name": props.name,
                    "memory_gb": round(props.total_memory / 1024**3, 3),
                    "capability": f"{props.major}.{props.minor}",
                }
            )
        if not any("L4" in device["name"] for device in report["cuda"]["devices"]):
            report["warnings"].append("CUDA is available, but no device name contains 'L4'.")
    elif require_cuda:
        report["errors"].append("CUDA is not available. Select a Lightning AI L4 GPU machine.")
