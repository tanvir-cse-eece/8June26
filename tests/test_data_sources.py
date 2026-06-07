from __future__ import annotations

import numpy as np
import wave

from rfml_l4.data_sources import _frames_from_iq_like_array
from rfml_l4.data_sources import index_wav_tree, prepare_iq_csv, stratified_indices


def test_stratified_indices_keeps_each_class() -> None:
    labels = np.asarray([0] * 10 + [1] * 10 + [2] * 10)
    idx = stratified_indices(labels, fraction=0.10, seed=7)
    sampled = labels[idx]
    assert set(sampled.tolist()) == {0, 1, 2}
    assert len(idx) == 3


def test_prepare_iq_csv_records_fraction_metadata(tmp_path) -> None:
    csv_path = tmp_path / "iq.csv"
    header = ["real_0", "imag_0", "real_1", "imag_1", "label"]
    lines = [",".join(header)]
    for label in [0, 1]:
        for idx in range(10):
            lines.append(f"{idx},{idx + 0.1},{idx + 1},{idx + 1.1},{label}")
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    metadata = prepare_iq_csv(
        csv_path=csv_path,
        out_dir=tmp_path / "out",
        source_id="fixture",
        fraction=0.10,
        frame_length=4,
        seed=42,
    )

    assert metadata["source_total_samples"] == 20
    assert metadata["num_samples"] == 2
    assert metadata["actual_fraction"] == 0.10
    assert metadata["splits"]["train"] + metadata["splits"]["val"] + metadata["splits"]["test"] == 2


def test_index_wav_tree_file_grouped_metadata(tmp_path) -> None:
    root = tmp_path / "wav_root"
    for label in ["radio_a", "radio_b"]:
        folder = root / label
        folder.mkdir(parents=True)
        for idx in range(5):
            path = folder / f"{label}_{idx}.wav"
            samples = np.zeros((32, 2), dtype=np.int16)
            samples[:, 0] = np.arange(32, dtype=np.int16)
            samples[:, 1] = np.arange(32, dtype=np.int16) * -1
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(50_000)
                wav.writeframes(samples.tobytes())

    metadata = index_wav_tree(
        root_dir=root,
        out_dir=tmp_path / "out",
        source_id="wav_fixture",
        fraction=0.20,
        frame_length=16,
        seed=42,
    )

    assert metadata["source_total_files"] == 10
    assert metadata["selected_files"] == 6
    assert metadata["actual_file_fraction"] == 0.60
    assert metadata["selected_file_counts_by_label"] == {"radio_a": 3, "radio_b": 3}
    assert metadata["splits"]["train"] > 0
    assert metadata["splits"]["val"] > 0
    assert metadata["splits"]["test"] > 0
    assert metadata["file_format"] == "wav_iq"


def test_frames_from_iq_like_array_handles_complex_mat_series() -> None:
    series = (np.arange(32, dtype=np.float32) + 1j * np.arange(32, dtype=np.float32)).astype(np.complex64)
    frames = _frames_from_iq_like_array(series, frame_length=8)

    assert frames.shape == (4, 2, 8)
    assert np.isfinite(frames).all()
