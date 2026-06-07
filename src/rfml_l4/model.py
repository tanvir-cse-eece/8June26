from __future__ import annotations

from typing import Any

import torch
from lightning import LightningModule
from torch import nn
from torch.nn import functional as F
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score


class SqueezeExcite1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(16, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv1d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class MultiScaleBlock(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        branch_channels = channels // 4
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(channels, branch_channels, kernel_size=3, padding=1, groups=1),
                nn.Conv1d(channels, branch_channels, kernel_size=5, padding=2, groups=1),
                nn.Conv1d(channels, branch_channels, kernel_size=9, padding=4, groups=1),
                nn.Conv1d(channels, branch_channels, kernel_size=3, padding=2, dilation=2, groups=1),
            ]
        )
        merged = branch_channels * len(self.branches)
        self.proj = nn.Sequential(
            nn.BatchNorm1d(merged),
            nn.GELU(),
            nn.Conv1d(merged, channels, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.se = SqueezeExcite1d(channels)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([branch(x) for branch in self.branches], dim=1)
        y = self.se(self.proj(y))
        return self.norm(x + y)


class AttentionPool1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x), dim=-1)
        return torch.sum(x * weights, dim=-1)


class RFEncoder(nn.Module):
    def __init__(self, channels: int, blocks: int, dropout: float, attention_pool: bool) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[MultiScaleBlock(channels, dropout) for _ in range(blocks)])
        self.pool = AttentionPool1d(channels) if attention_pool else nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.blocks(self.stem(x))
        pooled = self.pool(z)
        if pooled.ndim == 3:
            pooled = pooled.squeeze(-1)
        return pooled


class BaselineCNNEncoder(nn.Module):
    def __init__(self, channels: int, dropout: float, attention_pool: bool) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels * 2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.pool = AttentionPool1d(channels) if attention_pool else nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        pooled = self.pool(z)
        if pooled.ndim == 3:
            pooled = pooled.squeeze(-1)
        return pooled


class SourceAwareRFClassifier(LightningModule):
    def __init__(
        self,
        num_classes_by_source: list[int],
        source_ids: list[str],
        channels: int = 192,
        blocks: int = 6,
        dropout: float = 0.15,
        attention_pool: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 80,
        warmup_epochs: int = 3,
        label_smoothing: float = 0.05,
        model_name: str = "ms_rfnet",
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        if model_name == "ms_rfnet":
            self.encoder = RFEncoder(channels, blocks, dropout, attention_pool)
        elif model_name in {"baseline_cnn", "rfcnn_baseline"}:
            self.encoder = BaselineCNNEncoder(channels, dropout, attention_pool)
        else:
            raise ValueError(f"unknown model_name: {model_name}")
        self.heads = nn.ModuleList([nn.Linear(channels, n) for n in num_classes_by_source])
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs
        self.label_smoothing = label_smoothing
        self.source_ids = source_ids
        self.val_acc = nn.ModuleList([MulticlassAccuracy(num_classes=n) for n in num_classes_by_source])
        self.val_f1 = nn.ModuleList([MulticlassF1Score(num_classes=n, average="macro") for n in num_classes_by_source])
        self.test_acc = nn.ModuleList([MulticlassAccuracy(num_classes=n) for n in num_classes_by_source])
        self.test_f1 = nn.ModuleList([MulticlassF1Score(num_classes=n, average="macro") for n in num_classes_by_source])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = self.encoder(x)
        return [head(features) for head in self.heads]

    def _step(self, batch: dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        features = self.encoder(batch["x"])
        losses: list[torch.Tensor] = []
        for source_idx, head in enumerate(self.heads):
            mask = batch["source"] == source_idx
            if not torch.any(mask):
                continue
            logits = head(features[mask])
            target = batch["y"][mask]
            loss = F.cross_entropy(logits, target, label_smoothing=self.label_smoothing)
            losses.append(loss)
            preds = torch.argmax(logits, dim=1)
            source_name = self.source_ids[source_idx]
            if stage == "val":
                self.val_acc[source_idx].update(preds, target)
                self.val_f1[source_idx].update(preds, target)
            elif stage == "test":
                self.test_acc[source_idx].update(preds, target)
                self.test_f1[source_idx].update(preds, target)
            self.log(f"{stage}/{source_name}_loss", loss, prog_bar=False, on_epoch=True)
        if not losses:
            raise RuntimeError("batch contained no known source indices")
        total = torch.stack(losses).mean()
        self.log(f"{stage}/loss", total, prog_bar=True, on_epoch=True)
        return total

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "test")

    def on_validation_epoch_end(self) -> None:
        self._log_epoch_metrics("val", self.val_acc, self.val_f1)

    def on_test_epoch_end(self) -> None:
        self._log_epoch_metrics("test", self.test_acc, self.test_f1)

    def _log_epoch_metrics(self, stage: str, accs: nn.ModuleList, f1s: nn.ModuleList) -> None:
        values = []
        for idx, source_name in enumerate(self.source_ids):
            acc = accs[idx].compute()
            f1 = f1s[idx].compute()
            self.log(f"{stage}/{source_name}_acc", acc, prog_bar=True)
            self.log(f"{stage}/{source_name}_macro_f1", f1, prog_bar=False)
            values.append(acc)
            accs[idx].reset()
            f1s[idx].reset()
        if values:
            mean_acc = torch.stack(values).mean()
            self.log(f"{stage}/mean_source_acc", mean_acc, prog_bar=True)
            self.log(f"{stage}_mean_source_acc", mean_acc, prog_bar=False)

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        total_steps = max(1, self.trainer.estimated_stepping_batches)
        warmup_steps = int(total_steps * (self.warmup_epochs / max(1, self.max_epochs)))

        def schedule(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return max(1e-3, step / warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi))).item()

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
