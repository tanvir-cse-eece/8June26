from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from .config import load_config
from .config import write_json
from .datasets import RFDataModule
from .model import SourceAwareRFClassifier


def run_train(
    config_path: Path,
    data_dir: Path,
    output_dir: Path,
    ckpt: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> None:
    cfg = load_config(config_path)
    _apply_runtime_overrides(cfg, batch_size=batch_size, num_workers=num_workers)
    seed_everything(int(cfg.get("seed", 42)), workers=True)
    _set_gpu_perf_flags()
    data = _data_module(cfg, data_dir)
    data.setup("fit")
    model = _model(cfg, data)
    if bool(cfg.get("model", {}).get("compile", False)):
        model.encoder = torch.compile(model.encoder)  # type: ignore[assignment]
    export_run_manifest(cfg, data, model, output_dir / "run_manifest.json")
    trainer = _trainer(cfg, output_dir)
    trainer.fit(model, datamodule=data, ckpt_path=ckpt)
    trainer.test(model, datamodule=data, ckpt_path="best")
    export_metrics(trainer, output_dir / "metrics")
    export_evaluation_artifacts(model, data, output_dir / "metrics")


def run_test(
    config_path: Path,
    data_dir: Path,
    output_dir: Path,
    ckpt: str,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> None:
    cfg = load_config(config_path)
    _apply_runtime_overrides(cfg, batch_size=batch_size, num_workers=num_workers)
    seed_everything(int(cfg.get("seed", 42)), workers=True)
    _set_gpu_perf_flags()
    data = _data_module(cfg, data_dir)
    data.setup("test")
    model = _model(cfg, data)
    export_run_manifest(cfg, data, model, output_dir / "run_manifest.json")
    trainer = _trainer(cfg, output_dir)
    trainer.test(model, datamodule=data, ckpt_path=ckpt)
    export_metrics(trainer, output_dir / "metrics")
    export_evaluation_artifacts(model, data, output_dir / "metrics")


def _set_gpu_perf_flags() -> None:
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _apply_runtime_overrides(
    cfg: dict[str, Any],
    batch_size: int | None,
    num_workers: int | None,
) -> None:
    if batch_size is not None:
        cfg.setdefault("data", {})["batch_size"] = batch_size
    if num_workers is not None:
        cfg.setdefault("data", {})["num_workers"] = num_workers


def _data_module(cfg: dict[str, Any], data_dir: Path) -> RFDataModule:
    data_cfg = cfg["data"]
    return RFDataModule(
        data_dir=data_dir,
        batch_size=int(data_cfg["batch_size"]),
        num_workers=int(data_cfg["num_workers"]),
        pin_memory=bool(data_cfg["pin_memory"]),
        persistent_workers=bool(data_cfg["persistent_workers"]),
        prefetch_factor=int(data_cfg["prefetch_factor"]),
    )


def _model(cfg: dict[str, Any], data: RFDataModule) -> SourceAwareRFClassifier:
    model_cfg = cfg["model"]
    optim_cfg = cfg["optim"]
    return SourceAwareRFClassifier(
        num_classes_by_source=data.num_classes_by_source,
        source_ids=data.source_ids,
        channels=int(model_cfg["channels"]),
        blocks=int(model_cfg["blocks"]),
        dropout=float(model_cfg["dropout"]),
        attention_pool=bool(model_cfg["attention_pool"]),
        lr=float(optim_cfg["lr"]),
        weight_decay=float(optim_cfg["weight_decay"]),
        max_epochs=int(optim_cfg["max_epochs"]),
        warmup_epochs=int(optim_cfg["warmup_epochs"]),
        label_smoothing=float(optim_cfg["label_smoothing"]),
        model_name=str(model_cfg.get("name", "ms_rfnet")),
    )


def export_run_manifest(
    cfg: dict[str, Any],
    data: RFDataModule,
    model: SourceAwareRFClassifier,
    path: Path,
) -> None:
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    payload = {
        "config": cfg,
        "sources": data.source_metadata,
        "source_ids": data.source_ids,
        "num_classes_by_source": data.num_classes_by_source,
        "data_plan": {
            "batch_size": int(cfg["data"]["batch_size"]),
            "num_workers": int(cfg["data"]["num_workers"]),
            "pin_memory": bool(cfg["data"]["pin_memory"]),
            "persistent_workers": bool(cfg["data"]["persistent_workers"]),
            "prefetch_factor": int(cfg["data"]["prefetch_factor"]),
            "train_samples": int(len(data.train_data)),
            "val_samples": int(len(data.val_data)),
            "test_samples": int(len(data.test_data)),
            "estimated_train_steps_per_epoch": int(data.estimated_steps("train")),
            "drop_last_train": bool(data.drop_last("train")),
        },
        "performance_flags": {
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "compile_encoder": bool(cfg.get("model", {}).get("compile", False)),
            "precision": str(cfg.get("trainer", {}).get("precision", "")),
        },
        "model": {
            "class": model.__class__.__name__,
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
        },
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        payload["gpu"] = {
            "name": props.name,
            "total_memory_gb": round(props.total_memory / 1024**3, 3),
            "capability": f"{props.major}.{props.minor}",
        }
    write_json(path, payload)


def _trainer(cfg: dict[str, Any], output_dir: Path) -> Trainer:
    trainer_cfg = cfg["trainer"]
    metric_cfg = cfg.get("metrics", {})
    loggers = []
    if bool(metric_cfg.get("csv", True)):
        loggers.append(CSVLogger(save_dir=str(output_dir), name="csv"))
    if bool(metric_cfg.get("tensorboard", True)):
        loggers.append(TensorBoardLogger(save_dir=str(output_dir), name="tensorboard"))
    if bool(metric_cfg.get("wandb", False)):
        try:
            from lightning.pytorch.loggers import WandbLogger
        except ImportError as exc:
            raise RuntimeError("Install with `pip install -e .[wandb]` to enable W&B logging.") from exc
        loggers.append(WandbLogger(project="rfml-l4-research", save_dir=str(output_dir)))

    callbacks = [
        ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="epoch={epoch:03d}-val_mean_source_acc={val_mean_source_acc:.4f}",
            monitor="val_mean_source_acc",
            mode="max",
            save_top_k=2,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="step"),
        L4TelemetryCallback(),
    ]
    return Trainer(
        accelerator=trainer_cfg["accelerator"],
        devices=trainer_cfg["devices"],
        precision=trainer_cfg["precision"],
        max_epochs=int(cfg["optim"]["max_epochs"]),
        gradient_clip_val=float(trainer_cfg["gradient_clip_val"]),
        log_every_n_steps=int(trainer_cfg["log_every_n_steps"]),
        deterministic=bool(trainer_cfg["deterministic"]),
        benchmark=bool(trainer_cfg["benchmark"]),
        accumulate_grad_batches=int(trainer_cfg["accumulate_grad_batches"]),
        default_root_dir=str(output_dir),
        logger=loggers,
        callbacks=callbacks,
    )


class L4TelemetryCallback(Callback):
    def __init__(self) -> None:
        super().__init__()
        self._train_samples = 0
        self._train_start: float | None = None

    def on_train_epoch_start(self, trainer: Trainer, pl_module: SourceAwareRFClassifier) -> None:
        import time

        self._train_samples = 0
        self._train_start = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: SourceAwareRFClassifier,
        outputs: Any,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
    ) -> None:
        self._train_samples += int(batch["x"].shape[0])

    def on_train_epoch_end(self, trainer: Trainer, pl_module: SourceAwareRFClassifier) -> None:
        import time

        if self._train_start is None:
            return
        elapsed = max(1e-6, time.perf_counter() - self._train_start)
        pl_module.log("perf/train_samples_per_sec", self._train_samples / elapsed, prog_bar=False)
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            reserved_gb = torch.cuda.max_memory_reserved() / 1024**3
            pl_module.log("perf/peak_gpu_memory_gb", peak_gb, prog_bar=False)
            pl_module.log("perf/peak_reserved_gpu_memory_gb", reserved_gb, prog_bar=False)


def export_metrics(trainer: Trainer, metrics_dir: Path) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        key: float(value.detach().cpu()) if hasattr(value, "detach") else value
        for key, value in trainer.callback_metrics.items()
    }
    (metrics_dir / "metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    with (metrics_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in sorted(payload.items()):
            writer.writerow([key, value])


def export_evaluation_artifacts(
    model: SourceAwareRFClassifier,
    data: RFDataModule,
    metrics_dir: Path,
) -> None:
    try:
        from sklearn.metrics import classification_report, confusion_matrix
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required for paper metric exports.") from exc

    metrics_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    rows: list[dict[str, Any]] = []
    by_source: dict[str, dict[str, list[int]]] = {
        source_id: {"y_true": [], "y_pred": []} for source_id in data.source_ids
    }
    with torch.inference_mode():
        for batch in data.test_dataloader():
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            source = batch["source"].to(device, non_blocking=True)
            features = model.encoder(x)
            for source_idx, head in enumerate(model.heads):
                mask = source == source_idx
                if not torch.any(mask):
                    continue
                logits = head(features[mask])
                preds = torch.argmax(logits, dim=1)
                source_id = data.source_ids[source_idx]
                true_ids = y[mask].detach().cpu().numpy().astype(int).tolist()
                pred_ids = preds.detach().cpu().numpy().astype(int).tolist()
                labels = data.source_metadata[source_id]["label_names"]
                by_source[source_id]["y_true"].extend(true_ids)
                by_source[source_id]["y_pred"].extend(pred_ids)
                for true_id, pred_id in zip(true_ids, pred_ids, strict=True):
                    rows.append(
                        {
                            "source_id": source_id,
                            "true_label_id": true_id,
                            "true_label": labels[true_id],
                            "pred_label_id": pred_id,
                            "pred_label": labels[pred_id],
                        }
                    )
    _write_predictions(metrics_dir / "predictions.csv", rows)
    summary: dict[str, Any] = {}
    report_rows: list[dict[str, Any]] = []
    for source_id, payload in by_source.items():
        labels = data.source_metadata[source_id]["label_names"]
        y_true = payload["y_true"]
        y_pred = payload["y_pred"]
        if not y_true:
            continue
        label_ids = list(range(len(labels)))
        matrix = confusion_matrix(y_true, y_pred, labels=label_ids)
        _write_confusion_matrix(metrics_dir / f"confusion_matrix_{source_id}.csv", matrix, labels)
        report = classification_report(
            y_true,
            y_pred,
            labels=label_ids,
            target_names=labels,
            output_dict=True,
            zero_division=0,
        )
        summary[source_id] = {
            "accuracy": float(report["accuracy"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "support": int(np.sum(matrix)),
        }
        for label_name, metrics in report.items():
            if label_name == "accuracy":
                report_rows.append(
                    {
                        "source_id": source_id,
                        "label": "accuracy",
                        "precision": "",
                        "recall": "",
                        "f1": float(metrics),
                        "support": int(np.sum(matrix)),
                    }
                )
            else:
                report_rows.append(
                    {
                        "source_id": source_id,
                        "label": label_name,
                        "precision": float(metrics["precision"]),
                        "recall": float(metrics["recall"]),
                        "f1": float(metrics["f1-score"]),
                        "support": int(metrics["support"]),
                    }
                )
    (metrics_dir / "paper_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_report(metrics_dir / "classification_report.csv", report_rows)


def _write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["source_id", "true_label_id", "true_label", "pred_label_id", "pred_label"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_confusion_matrix(path: Path, matrix: np.ndarray, labels: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *labels])
        for label, row in zip(labels, matrix.tolist(), strict=True):
            writer.writerow([label, *row])


def _write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["source_id", "label", "precision", "recall", "f1", "support"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
