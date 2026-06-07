from __future__ import annotations

import json

import numpy as np

from rfml_l4.reporting import validate_prepared_data
from rfml_l4.reporting import verify_results


def test_verify_results_accepts_complete_metric_artifacts(tmp_path) -> None:
    output_dir = tmp_path / "run"
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "cuda_available": True,
                "gpu": {"name": "NVIDIA L4"},
                "config": {"data": {"batch_size": 4096}},
            }
        ),
        encoding="utf-8",
    )
    (metrics_dir / "metrics.csv").write_text("metric,value\ntest_acc,0.5\n", encoding="utf-8")
    (metrics_dir / "metrics.json").write_text('{"test_acc": 0.5}\n', encoding="utf-8")
    (metrics_dir / "paper_metrics_summary.json").write_text(
        json.dumps(
            {
                "source_a": {
                    "accuracy": 0.5,
                    "macro_f1": 0.5,
                    "weighted_f1": 0.5,
                    "support": 2,
                }
            }
        ),
        encoding="utf-8",
    )
    (metrics_dir / "classification_report.csv").write_text(
        "source_id,label,precision,recall,f1,support\nsource_a,accuracy,,,0.5,2\n",
        encoding="utf-8",
    )
    (metrics_dir / "predictions.csv").write_text(
        "source_id,true_label_id,true_label,pred_label_id,pred_label\nsource_a,0,a,0,a\n",
        encoding="utf-8",
    )
    (metrics_dir / "confusion_matrix_source_a.csv").write_text(
        "true\\pred,a\na,1\n",
        encoding="utf-8",
    )

    verify_results(output_dir, require_cuda=True, require_l4=True)

    batch_tuning_path = tmp_path / "batch_tuning.json"
    batch_tuning_path.write_text('{"recommended_batch_size": 4096}\n', encoding="utf-8")
    verify_results(output_dir, require_cuda=True, require_l4=True, batch_tuning=batch_tuning_path)


def test_validate_prepared_data_accepts_real_fractioned_shards(tmp_path) -> None:
    data_dir = tmp_path / "prepared"
    source_dir = data_dir / "source_a"
    source_dir.mkdir(parents=True)
    metadata = {
        "source_id": "source_a",
        "num_samples": 6,
        "frame_length": 8,
        "num_classes": 2,
        "label_names": ["a", "b"],
        "splits": {"train": 2, "val": 2, "test": 2},
        "source_total_samples": 60,
        "requested_fraction": 0.10,
        "actual_fraction": 0.10,
        "real_capture": True,
        "doi": "10.0000/example",
        "license": "CC-BY-4.0",
    }
    (source_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (data_dir / "dataset_metadata.json").write_text(
        json.dumps({"fraction": 0.10, "sources": {"source_a": metadata}}),
        encoding="utf-8",
    )
    for split in ("train", "val", "test"):
        x = np.ones((2, 2, 8), dtype=np.float32)
        y = np.asarray([0, 1], dtype=np.int64)
        np.savez_compressed(source_dir / f"{split}.npz", x=x, y=y, source_id="source_a")

    validate_prepared_data(
        data_dir=data_dir,
        expected_fraction=0.10,
        min_sources=1,
        require_real=True,
        require_nonempty_splits=True,
    )
