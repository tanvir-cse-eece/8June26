from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .config import load_config
from .datasets import RFDataModule
from .model import SourceAwareRFClassifier
from .train import _model, _set_gpu_perf_flags


def tune_batch(
    config_path: Path,
    data_dir: Path,
    output_dir: Path,
    candidates: list[int],
    memory_fraction: float,
    min_batch: int = 512,
    max_batch: int = 65536,
    refine: bool = True,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for L4 batch tuning.")
    cfg = load_config(config_path)
    _set_gpu_perf_flags()
    auto_mode = not candidates
    if not candidates:
        candidates = _auto_candidates(
            min_batch=min_batch,
            max_batch=max_batch,
            config_batch_size=int(cfg["data"]["batch_size"]),
        )
    data_cfg = dict(cfg["data"])
    data_cfg["batch_size"] = min(candidates)
    data_cfg["num_workers"] = 0
    data = RFDataModule(
        data_dir=data_dir,
        batch_size=int(data_cfg["batch_size"]),
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=int(data_cfg.get("prefetch_factor", 2)),
    )
    data.setup("fit")
    model = _model(cfg, data).cuda().train()
    if bool(cfg.get("model", {}).get("compile", False)):
        model.encoder = torch.compile(model.encoder)  # type: ignore[assignment]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["optim"]["lr"]))
    device = torch.device("cuda")
    total_mem = torch.cuda.get_device_properties(0).total_memory
    precision = str(cfg.get("trainer", {}).get("precision", "bf16-mixed"))
    autocast_dtype = _autocast_dtype(precision)
    results: list[dict[str, float | int | str | bool]] = []
    best = None
    first_failed_batch = None
    for batch_size in candidates:
        probe = _probe_batch_size(
            data=data,
            model=model,
            optimizer=optimizer,
            batch_size=batch_size,
            device=device,
            autocast_dtype=autocast_dtype,
            total_mem=total_mem,
            memory_fraction=memory_fraction,
        )
        results.append(probe)
        if probe["status"] == "ok":
            best = batch_size
        elif first_failed_batch is None:
            first_failed_batch = batch_size
        if probe["status"] == "oom":
            break
    if refine and best is not None and first_failed_batch is not None:
        low = best
        high = first_failed_batch
        while high - low > 64:
            batch_size = ((low + high) // 2 // 64) * 64
            if batch_size <= low or batch_size >= high:
                break
            if any(int(row["batch_size"]) == batch_size for row in results):
                break
            probe = _probe_batch_size(
                data=data,
                model=model,
                optimizer=optimizer,
                batch_size=batch_size,
                device=device,
                autocast_dtype=autocast_dtype,
                total_mem=total_mem,
                memory_fraction=memory_fraction,
            )
            results.append(probe)
            if probe["status"] == "ok":
                best = batch_size
                low = batch_size
            else:
                high = batch_size
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "recommended_batch_size": best,
        "memory_fraction_limit": memory_fraction,
        "precision": precision,
        "compile": bool(cfg.get("model", {}).get("compile", False)),
        "candidate_mode": "auto" if auto_mode else "explicit",
        "min_batch": min_batch,
        "max_batch": max_batch,
        "gpu": _gpu_summary(),
        "results": sorted(results, key=lambda row: int(row["batch_size"])),
    }
    (output_dir / "batch_tuning.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def _probe_batch_size(
    data: RFDataModule,
    model: SourceAwareRFClassifier,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
    total_mem: int,
    memory_fraction: float,
) -> dict[str, float | int | str | bool]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        batch = _make_probe_batch(data, batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            loss = _source_aware_loss(model, batch)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = max(1e-6, time.perf_counter() - start)
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        used_fraction = peak / total_mem
        status = "ok" if used_fraction <= memory_fraction else "over_fraction"
        return {
            "batch_size": int(batch_size),
            "status": status,
            "peak_memory_gb": round(peak / 1024**3, 3),
            "reserved_memory_gb": round(reserved / 1024**3, 3),
            "used_fraction": round(used_fraction, 4),
            "elapsed_sec": round(elapsed, 3),
            "samples_per_sec": round(batch_size / elapsed, 3),
            "dataset_reuse": bool(batch_size > len(data.train_data)),
        }
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        return {"batch_size": int(batch_size), "status": "oom"}


def _auto_candidates(min_batch: int, max_batch: int, config_batch_size: int) -> list[int]:
    if min_batch <= 0 or max_batch < min_batch:
        raise ValueError("invalid auto batch range")
    values = {int(config_batch_size)}
    batch = min_batch
    while batch <= max_batch:
        values.add(int(batch))
        batch *= 2
    return sorted(value for value in values if min_batch <= value <= max_batch)


def _autocast_dtype(precision: str) -> torch.dtype:
    if precision.startswith("bf16"):
        return torch.bfloat16
    if precision.startswith("16"):
        return torch.float16
    return torch.bfloat16


def _gpu_summary() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "total_memory_gb": round(props.total_memory / 1024**3, 3),
        "capability": f"{props.major}.{props.minor}",
        "device_count": torch.cuda.device_count(),
    }


def _make_probe_batch(data: RFDataModule, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    dataset = data.train_data
    if len(dataset) == 0:
        raise RuntimeError("training dataset is empty")
    xs = []
    ys = []
    sources = []
    for idx in range(batch_size):
        item = dataset[idx % len(dataset)]
        xs.append(item["x"])
        ys.append(item["y"])
        sources.append(item["source"])
    return {
        "x": torch.stack(xs).to(device, non_blocking=True),
        "y": torch.stack(ys).to(device, non_blocking=True),
        "source": torch.stack(sources).to(device, non_blocking=True),
    }


def _source_aware_loss(model: SourceAwareRFClassifier, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    features = model.encoder(batch["x"])
    losses = []
    for source_idx, head in enumerate(model.heads):
        mask = batch["source"] == source_idx
        if not torch.any(mask):
            continue
        logits = head(features[mask])
        losses.append(F.cross_entropy(logits, batch["y"][mask], label_smoothing=model.label_smoothing))
    if not losses:
        raise RuntimeError("probe batch contained no known source indices")
    return torch.stack(losses).mean()
