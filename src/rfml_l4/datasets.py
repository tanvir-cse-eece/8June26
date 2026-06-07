from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lightning import LightningDataModule
from torch.utils.data import ConcatDataset, DataLoader, Dataset


class RFShardDataset(Dataset):
    def __init__(self, shard_path: Path, source_index: int) -> None:
        self.shard_path = shard_path
        self.source_index = source_index
        payload = np.load(shard_path)
        self.x = payload["x"].astype(np.float32)
        self.y = payload["y"].astype(np.int64)

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "x": torch.from_numpy(self.x[idx]),
            "y": torch.tensor(int(self.y[idx]), dtype=torch.long),
            "source": torch.tensor(self.source_index, dtype=torch.long),
        }


class RFDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: Path,
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
        persistent_workers: bool,
        prefetch_factor: int,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers and num_workers > 0
        self.prefetch_factor = prefetch_factor
        self.source_metadata = self._load_source_metadata()
        self.source_ids = list(self.source_metadata)
        self.num_classes_by_source = [
            int(self.source_metadata[source_id]["num_classes"]) for source_id in self.source_ids
        ]

    def _load_source_metadata(self) -> dict[str, Any]:
        sources: dict[str, Any] = {}
        for metadata_path in sorted(self.data_dir.glob("*/metadata.json")):
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            sources[payload["source_id"]] = payload
        if not sources:
            raise FileNotFoundError(f"no source metadata found under {self.data_dir}")
        return sources

    def setup(self, stage: str | None = None) -> None:
        self.train_data = self._split_dataset("train")
        self.val_data = self._split_dataset("val")
        self.test_data = self._split_dataset("test")

    def _split_dataset(self, split: str) -> Dataset:
        datasets: list[Dataset] = []
        for source_index, source_id in enumerate(self.source_ids):
            shard = self.data_dir / source_id / f"{split}.npz"
            if shard.exists():
                datasets.append(RFShardDataset(shard, source_index))
        if not datasets:
            raise FileNotFoundError(f"no {split} shards found under {self.data_dir}")
        return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_data, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_data, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_data, shuffle=False)

    def _loader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        kwargs: dict[str, Any] = {}
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
            kwargs["persistent_workers"] = self.persistent_workers
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=shuffle and len(dataset) >= self.batch_size,
            **kwargs,
        )

    def drop_last(self, split: str) -> bool:
        dataset = getattr(self, f"{split}_data")
        return split == "train" and len(dataset) >= self.batch_size

    def estimated_steps(self, split: str) -> int:
        dataset = getattr(self, f"{split}_data")
        if split == "train" and self.drop_last(split):
            return max(1, len(dataset) // self.batch_size)
        return max(1, (len(dataset) + self.batch_size - 1) // self.batch_size)
