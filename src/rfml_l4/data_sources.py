from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import random
import shutil
import subprocess
import tarfile
import urllib.request
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import load_config, write_json


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    payload: dict[str, Any]

    @property
    def kind(self) -> str:
        return str(self.payload.get("kind", "manual"))

    @property
    def parser(self) -> str:
        return str(self.payload.get("parser", "manual"))

    @property
    def title(self) -> str:
        return str(self.payload.get("title", self.source_id))

    @property
    def record_id(self) -> int | None:
        value = self.payload.get("record_id")
        return int(value) if value is not None else None

    @property
    def files(self) -> list[dict[str, Any]]:
        return list(self.payload.get("files", []))

    @property
    def real_capture(self) -> bool:
        return bool(self.payload.get("real_capture", False))


def load_source_specs(path: Path) -> dict[str, SourceSpec]:
    payload = load_config(path)
    sources = payload.get("sources")
    if not isinstance(sources, dict):
        raise ValueError(f"{path} must contain a top-level `sources` mapping")
    return {source_id: SourceSpec(source_id, spec) for source_id, spec in sources.items()}


def get_zenodo_record(record_id: int) -> dict[str, Any]:
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record_id}", timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_url(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as f:
        shutil.copyfileobj(response, f, length=1024 * 1024)
    tmp.replace(dest)
    return dest


def download_url_with_headers(
    url: str,
    dest: Path,
    headers: dict[str, str],
    force: bool = False,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as f:
        shutil.copyfileobj(response, f, length=1024 * 1024)
    tmp.replace(dest)
    return dest


def download_zenodo_files(spec: SourceSpec, raw_root: Path, force: bool = False) -> list[Path]:
    if spec.record_id is None:
        raise ValueError(f"{spec.source_id} is missing record_id")
    record = get_zenodo_record(spec.record_id)
    file_by_key = {item["key"]: item for item in record.get("files", [])}
    source_dir = raw_root / spec.source_id
    source_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for wanted in spec.files:
        key = wanted["key"]
        if key not in file_by_key:
            raise FileNotFoundError(f"{key} not listed in Zenodo record {spec.record_id}")
        url = file_by_key[key]["links"]["self"]
        dest = source_dir / key
        download_url(url, dest, force=force)
        checksum = wanted.get("checksum") or file_by_key[key].get("checksum")
        if checksum and checksum.startswith("md5:"):
            actual = md5_file(dest)
            expected = checksum.split(":", 1)[1]
            if actual.lower() != expected.lower():
                raise RuntimeError(f"checksum mismatch for {dest}: {actual} != {expected}")
        downloaded.append(dest)
    write_json(source_dir / "zenodo_record.json", record)
    return downloaded


def download_mendeley_files(spec: SourceSpec, raw_root: Path, force: bool = False) -> list[Path]:
    source_dir = raw_root / spec.source_id
    existing = _existing_raw_files(source_dir)
    if existing and not force:
        return existing
    token_env = str(spec.payload.get("auth_env", "MENDELEY_ACCESS_TOKEN"))
    token = os.environ.get(token_env)
    if not token:
        raise RuntimeError(
            f"{spec.source_id} requires manual files in {source_dir} or a Mendeley token in ${token_env}. "
            "No synthetic or placeholder data will be created."
        )
    dataset_id = spec.payload["dataset_id"]
    version = spec.payload.get("version")
    query = f"?version={version}" if version is not None else ""
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    files_url = f"https://api.data.mendeley.com/datasets/{dataset_id}/files{query}"
    request = urllib.request.Request(files_url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        files = json.loads(response.read().decode("utf-8"))
    if isinstance(files, dict):
        files = files.get("files") or files.get("results") or files.get("data") or []
    if not isinstance(files, list) or not files:
        raise RuntimeError(f"Mendeley API returned no downloadable files for {spec.source_id}")
    source_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for item in files:
        filename = item.get("filename") or item.get("name") or item.get("id")
        if not filename:
            continue
        download_url = (
            item.get("content_details", {}).get("download_url")
            or item.get("download_url")
            or _mendeley_file_redirect_url(dataset_id, item["id"], version)
        )
        dest = source_dir / str(filename)
        download_url_with_headers(download_url, dest, headers=headers, force=force)
        downloaded.append(dest)
    write_json(source_dir / "mendeley_files.json", {"files": files})
    return downloaded


def _mendeley_file_redirect_url(dataset_id: str, file_id: str, version: int | str | None) -> str:
    version_query = f"?version={version}" if version is not None else ""
    return f"https://api.data.mendeley.com/datasets/{dataset_id}/files/{file_id}/file_downloaded{version_query}"


def _existing_raw_files(source_dir: Path) -> list[Path]:
    if not source_dir.exists():
        return []
    return [path for path in source_dir.rglob("*") if path.is_file() and not path.name.endswith(".json")]


def extract_archive(archive_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / ".extracted"
    if marker.exists():
        return dest_dir
    suffixes = "".join(archive_path.suffixes).lower()
    if suffixes.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            _safe_extract_zip(zf, dest_dir)
    elif suffixes.endswith(".tar.bz2"):
        with tarfile.open(archive_path, "r:bz2") as tf:
            _safe_extract_tar(tf, dest_dir)
    elif suffixes.endswith(".tar.gz") or suffixes.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            _safe_extract_tar(tf, dest_dir)
    elif suffixes.endswith(".rar"):
        extracted = _extract_rar_with_available_tool(archive_path, dest_dir)
        if not extracted:
            raise RuntimeError(
                f"Cannot extract {archive_path}. Install p7zip-full/unrar-free on Lightning AI, "
                "or `pip install patool rarfile` with a RAR backend."
            )
    else:
        raise ValueError(f"unsupported archive format: {archive_path}")
    marker.write_text("ok\n", encoding="utf-8")
    return dest_dir


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    root = dest_dir.resolve()
    for member in zf.infolist():
        target = (dest_dir / member.filename).resolve()
        if not _is_relative_to(target, root):
            raise RuntimeError(f"unsafe archive member path: {member.filename}")
    zf.extractall(dest_dir)


def _safe_extract_tar(tf: tarfile.TarFile, dest_dir: Path) -> None:
    root = dest_dir.resolve()
    for member in tf.getmembers():
        target = (dest_dir / member.name).resolve()
        if not _is_relative_to(target, root):
            raise RuntimeError(f"unsafe archive member path: {member.name}")
    tf.extractall(dest_dir)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _extract_rar_with_available_tool(archive_path: Path, dest_dir: Path) -> bool:
    commands = [
        ["unar", "-f", "-o", str(dest_dir), str(archive_path)],
        ["7zz", "x", f"-o{dest_dir}", str(archive_path), "-y"],
        ["7z", "x", f"-o{dest_dir}", str(archive_path), "-y"],
        ["bsdtar", "-xf", str(archive_path), "-C", str(dest_dir)],
    ]
    for command in commands:
        if shutil.which(command[0]) is None:
            continue
        try:
            subprocess.run(command, check=True)
            return True
        except subprocess.CalledProcessError as exc:
            print(
                f"[extract] {command[0]} could not extract {archive_path} "
                f"(exit {exc.returncode}); trying another RAR backend"
            )
            _clear_extraction_dir(dest_dir)
    try:
        import patoolib
    except ImportError:
        return False
    try:
        patoolib.extract_archive(str(archive_path), outdir=str(dest_dir))
        return True
    except Exception as exc:
        print(f"[extract] patool could not extract {archive_path}: {exc}")
        _clear_extraction_dir(dest_dir)
        return False


def _clear_extraction_dir(dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for path in dest_dir.iterdir():
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def stratified_indices(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        count = max(1, int(round(len(idx) * fraction)))
        selected.append(idx[:count])
    if not selected:
        return np.empty((0,), dtype=np.int64)
    merged = np.concatenate(selected).astype(np.int64)
    rng.shuffle(merged)
    return merged


def split_indices(labels: np.ndarray, seed: int, train: float = 0.70, val: float = 0.15) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    output = {"train": [], "val": [], "test": []}
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        if len(idx) == 1:
            n_train = 1
            n_val = 0
        elif len(idx) == 2:
            n_train = 1
            n_val = 0
        else:
            n_train = max(1, int(len(idx) * train))
            n_val = max(1, int(len(idx) * val))
            if n_train + n_val >= len(idx):
                n_train = max(1, len(idx) - 2)
                n_val = 1
        output["train"].append(idx[:n_train])
        output["val"].append(idx[n_train : n_train + n_val])
        output["test"].append(idx[n_train + n_val :])
    return {
        key: np.concatenate(parts).astype(np.int64) if parts else np.empty((0,), dtype=np.int64)
        for key, parts in output.items()
    }


def normalize_power(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    power = np.mean(np.square(x), axis=(1, 2), keepdims=True)
    return x / np.sqrt(power + eps)


def prepare_iq_csv(
    csv_path: Path,
    out_dir: Path,
    source_id: str,
    fraction: float,
    frame_length: int,
    seed: int,
    max_rows: int | None = None,
) -> dict[str, Any]:
    rows: list[list[float]] = []
    labels: list[str] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        real_cols = sorted([c for c in reader.fieldnames or [] if c.startswith("real_")], key=_suffix_int)
        imag_cols = sorted([c for c in reader.fieldnames or [] if c.startswith("imag_")], key=_suffix_int)
        if "label" not in (reader.fieldnames or []):
            raise ValueError(f"{csv_path} must contain a `label` column")
        if len(real_cols) != len(imag_cols):
            raise ValueError(f"{csv_path} has mismatched real/imag columns")
        keep = min(frame_length, len(real_cols))
        for row_idx, row in enumerate(reader):
            if max_rows is not None and row_idx >= max_rows:
                break
            sample: list[float] = []
            for i in range(keep):
                sample.append(float(row[real_cols[i]]))
            for i in range(keep):
                sample.append(float(row[imag_cols[i]]))
            rows.append(sample)
            labels.append(str(row["label"]))
    if not rows:
        raise ValueError(f"no rows read from {csv_path}")
    label_names = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    y_all = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    selected = stratified_indices(y_all, fraction=fraction, seed=seed)
    x_raw = np.asarray(rows, dtype=np.float32)[selected]
    length = x_raw.shape[1] // 2
    x = np.stack([x_raw[:, :length], x_raw[:, length:]], axis=1)
    if length < frame_length:
        x = np.pad(x, ((0, 0), (0, 0), (0, frame_length - length)))
    x = normalize_power(x.astype(np.float32))
    y = y_all[selected]
    return write_prepared_splits(
        out_dir,
        source_id,
        x,
        y,
        label_names,
        seed,
        extra_metadata={
            "source_total_samples": int(len(y_all)),
            "requested_fraction": float(fraction),
            "actual_fraction": float(len(y) / len(y_all)),
            "split_policy": "sample_stratified",
        },
    )


def prepare_hdf5_amr(
    root_or_file: Path,
    out_dir: Path,
    source_id: str,
    fraction: float,
    frame_length: int,
    seed: int,
    max_rows: int | None = None,
) -> dict[str, Any]:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("h5py is required for HDF5 AMR datasets. Install with `pip install h5py`.") from exc

    h5_paths = [root_or_file] if root_or_file.is_file() else sorted(root_or_file.rglob("*.h5")) + sorted(root_or_file.rglob("*.hdf5"))
    if not h5_paths:
        raise FileNotFoundError(f"no HDF5 files found under {root_or_file}")

    xs: list[np.ndarray] = []
    labels: list[str] = []
    remaining = max_rows
    for path in h5_paths:
        with h5py.File(path, "r") as h5:
            x_ds, y_ds = _find_hdf5_xy(h5)
            x_arr = _coerce_iq_array(np.asarray(x_ds))
            y_arr = _coerce_label_array(np.asarray(y_ds))
            if len(x_arr) != len(y_arr):
                raise ValueError(f"{path} has mismatched sample/label counts: {len(x_arr)} vs {len(y_arr)}")
            if remaining is not None:
                take = min(remaining, len(x_arr))
                x_arr = x_arr[:take]
                y_arr = y_arr[:take]
                remaining -= take
            x_arr = _resize_frames(x_arr, frame_length)
            xs.append(x_arr)
            labels.extend([str(item) for item in y_arr.tolist()])
        if remaining == 0:
            break
    if not xs:
        raise ValueError(f"no samples read from {root_or_file}")
    label_names = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    y_all = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    x_all = normalize_power(np.concatenate(xs, axis=0).astype(np.float32))
    selected = stratified_indices(y_all, fraction=fraction, seed=seed)
    return write_prepared_splits(
        out_dir,
        source_id,
        x_all[selected],
        y_all[selected],
        label_names,
        seed,
        extra_metadata={
            "source_total_samples": int(len(y_all)),
            "requested_fraction": float(fraction),
            "actual_fraction": float(len(selected) / len(y_all)),
            "split_policy": "sample_stratified",
        },
    )


def prepare_mat_iq_files(
    mat_paths: list[Path],
    out_dir: Path,
    source_id: str,
    fraction: float,
    frame_length: int,
    seed: int,
    max_rows: int | None = None,
) -> dict[str, Any]:
    xs: list[np.ndarray] = []
    labels: list[str] = []
    source_files: list[str] = []
    remaining = max_rows
    for path in mat_paths:
        if not path.exists():
            raise FileNotFoundError(path)
        frames = _read_mat_iq_frames(path, frame_length)
        if remaining is not None:
            take = min(remaining, len(frames))
            frames = frames[:take]
            remaining -= take
        if len(frames) == 0:
            continue
        label = _infer_mat_label(path)
        xs.append(frames)
        labels.extend([label] * len(frames))
        source_files.append(path.name)
        if remaining == 0:
            break
    if not xs:
        raise ValueError(f"no I/Q frames read from MATLAB files: {mat_paths}")
    label_names = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    y_all = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    x_all = np.concatenate(xs, axis=0).astype(np.float32)
    selected = stratified_indices(y_all, fraction=fraction, seed=seed)
    return write_prepared_splits(
        out_dir,
        source_id,
        x_all[selected],
        y_all[selected],
        label_names,
        seed,
        extra_metadata={
            "source_total_samples": int(len(y_all)),
            "requested_fraction": float(fraction),
            "actual_fraction": float(len(selected) / len(y_all)),
            "split_policy": "sample_stratified_mat_files",
            "source_files": source_files,
        },
    )


def _find_hdf5_xy(h5: Any) -> tuple[Any, Any]:
    datasets: list[tuple[str, Any]] = []

    def visitor(name: str, obj: Any) -> None:
        if hasattr(obj, "shape") and hasattr(obj, "dtype"):
            datasets.append((name, obj))

    h5.visititems(visitor)
    if not datasets:
        raise ValueError("HDF5 file contains no datasets")
    x_candidates = [
        (name, ds)
        for name, ds in datasets
        if len(ds.shape) >= 2 and _dataset_name_score(name, ("x", "iq", "signal", "data", "frames")) > 0
    ]
    if not x_candidates:
        x_candidates = [(name, ds) for name, ds in datasets if len(ds.shape) >= 2]
    x_name, x_ds = max(x_candidates, key=lambda item: (item[1].shape[0], len(item[1].shape)))
    n = x_ds.shape[0]
    y_candidates = [
        (name, ds)
        for name, ds in datasets
        if ds.shape[:1] == (n,) and name != x_name and _dataset_name_score(name, ("y", "label", "mod", "class", "target")) > 0
    ]
    if not y_candidates:
        y_candidates = [(name, ds) for name, ds in datasets if ds.shape[:1] == (n,) and name != x_name]
    if not y_candidates:
        raise ValueError("could not identify a label dataset in HDF5 file")
    return x_ds, max(y_candidates, key=lambda item: _dataset_name_score(item[0], ("label", "mod", "class", "target", "y")))[1]


def _dataset_name_score(name: str, tokens: tuple[str, ...]) -> int:
    lower = name.lower()
    return sum(1 for token in tokens if token in lower)


def _coerce_iq_array(arr: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(arr):
        arr = np.stack([arr.real, arr.imag], axis=1)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] % 2 != 0:
            raise ValueError(f"cannot infer I/Q channels from array shape {arr.shape}")
        half = arr.shape[1] // 2
        arr = np.stack([arr[:, :half], arr[:, half:]], axis=1)
    elif arr.ndim == 3:
        if arr.shape[1] == 2:
            pass
        elif arr.shape[2] == 2:
            arr = np.swapaxes(arr, 1, 2)
        else:
            raise ValueError(f"expected I/Q channel dimension of size 2, got {arr.shape}")
    else:
        raise ValueError(f"expected 2D/3D I/Q data, got {arr.shape}")
    return arr


def _coerce_label_array(arr: np.ndarray) -> np.ndarray:
    if arr.ndim > 1:
        if arr.shape[-1] > 1 and np.issubdtype(arr.dtype, np.number):
            return np.argmax(arr, axis=-1).astype(str)
        arr = arr.reshape(arr.shape[0], -1)[:, 0]
    if arr.dtype.kind in {"S", "O"}:
        return np.asarray([item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in arr])
    return arr.astype(str)


def _resize_frames(x: np.ndarray, frame_length: int) -> np.ndarray:
    if x.shape[-1] == frame_length:
        return x
    if x.shape[-1] > frame_length:
        return x[..., :frame_length]
    return np.pad(x, ((0, 0), (0, 0), (0, frame_length - x.shape[-1])))


def _read_mat_iq_frames(path: Path, frame_length: int) -> np.ndarray:
    array = _load_mat_numeric_candidate(path)
    return _frames_from_iq_like_array(array, frame_length)


def _load_mat_numeric_candidate(path: Path) -> np.ndarray:
    try:
        import h5py
    except ImportError:
        h5py = None
    if h5py is not None:
        try:
            candidates: list[tuple[str, np.ndarray]] = []
            with h5py.File(path, "r") as h5:
                def visitor(name: str, obj: Any) -> None:
                    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
                        try:
                            arr = np.asarray(obj)
                        except Exception:
                            return
                        if _is_numeric_iq_candidate(arr):
                            candidates.append((name, arr))

                h5.visititems(visitor)
            if candidates:
                return _best_iq_candidate(candidates)
        except OSError:
            pass
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise RuntimeError("scipy is required for non-HDF5 MATLAB .mat files. Install with `pip install scipy`.") from exc
    payload = loadmat(path, squeeze_me=True, struct_as_record=False)
    candidates = [
        (name, np.asarray(value))
        for name, value in payload.items()
        if not name.startswith("__") and _is_numeric_iq_candidate(np.asarray(value))
    ]
    if not candidates:
        raise ValueError(f"no numeric I/Q-like arrays found in {path}")
    return _best_iq_candidate(candidates)


def _is_numeric_iq_candidate(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return False
    return np.iscomplexobj(arr) or np.issubdtype(arr.dtype, np.number)


def _best_iq_candidate(candidates: list[tuple[str, np.ndarray]]) -> np.ndarray:
    def score(item: tuple[str, np.ndarray]) -> tuple[int, int, int]:
        name, arr = item
        lower = name.lower()
        name_score = sum(token in lower for token in ("iq", "rx", "signal", "data", "wave"))
        complex_score = 1 if np.iscomplexobj(arr) else 0
        shape_score = 1 if 2 in arr.shape else 0
        return (complex_score + shape_score, name_score, int(arr.size))

    return max(candidates, key=score)[1]


def _frames_from_iq_like_array(arr: np.ndarray, frame_length: int) -> np.ndarray:
    if np.iscomplexobj(arr):
        series = np.asarray(arr).reshape(-1)
        frames = len(series) // frame_length
        if frames == 0:
            return np.empty((0, 2, frame_length), dtype=np.float32)
        usable = series[: frames * frame_length].reshape(frames, frame_length)
        x = np.stack([usable.real, usable.imag], axis=1).astype(np.float32)
        return normalize_power(x)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        usable = arr[: len(arr) - (len(arr) % 2)]
        if len(usable) < 2:
            return np.empty((0, 2, frame_length), dtype=np.float32)
        iq = usable.reshape(-1, 2).T
        return _series_to_frames(iq, frame_length)
    if arr.ndim == 2 and 2 in arr.shape:
        iq = arr if arr.shape[0] == 2 else arr.T
        return _series_to_frames(iq, frame_length)
    if arr.ndim in {2, 3}:
        return normalize_power(_resize_frames(_coerce_iq_array(arr), frame_length).astype(np.float32))
    raise ValueError(f"cannot infer I/Q frames from MATLAB array shape {arr.shape}")


def _series_to_frames(iq: np.ndarray, frame_length: int) -> np.ndarray:
    frames = iq.shape[1] // frame_length
    if frames == 0:
        return np.empty((0, 2, frame_length), dtype=np.float32)
    x = iq[:, : frames * frame_length].reshape(2, frames, frame_length).transpose(1, 0, 2)
    return normalize_power(x.astype(np.float32))


def _infer_mat_label(path: Path) -> str:
    stem = path.stem.lower()
    for suffix in ("_20ms", "_long"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def _suffix_int(name: str) -> int:
    return int(name.rsplit("_", 1)[1])


def write_prepared_splits(
    out_dir: Path,
    source_id: str,
    x: np.ndarray,
    y: np.ndarray,
    label_names: list[str],
    seed: int,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_out = out_dir / source_id
    source_out.mkdir(parents=True, exist_ok=True)
    splits = split_indices(y, seed=seed)
    split_counts: dict[str, int] = {}
    for split, idx in splits.items():
        rng = np.random.default_rng(seed + len(split))
        rng.shuffle(idx)
        split_counts[split] = int(len(idx))
        np.savez_compressed(source_out / f"{split}.npz", x=x[idx], y=y[idx], source_id=source_id)
    metadata = {
        "source_id": source_id,
        "num_samples": int(len(y)),
        "frame_length": int(x.shape[-1]),
        "num_classes": int(len(label_names)),
        "label_names": label_names,
        "splits": split_counts,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    write_json(source_out / "metadata.json", metadata)
    return metadata


def index_complex_tree(
    root_dir: Path,
    out_dir: Path,
    source_id: str,
    fraction: float,
    frame_length: int,
    seed: int,
    dtype: str = "complex64",
    max_files: int | None = None,
) -> dict[str, Any]:
    paths = list(_iter_iq_binary_paths(root_dir))
    if max_files is not None:
        paths = paths[:max_files]
    if not paths:
        raise FileNotFoundError(f"no binary I/Q files found under {root_dir}")
    source_file_counts = _file_counts_by_label(paths, root_dir)
    if min(source_file_counts.values()) < 3:
        return _index_complex_tree_by_frame_regions(
            paths=paths,
            root_dir=root_dir,
            out_dir=out_dir,
            source_id=source_id,
            fraction=fraction,
            frame_length=frame_length,
            seed=seed,
            dtype=dtype,
            source_file_counts=source_file_counts,
        )
    selected_files = _select_balanced_files(paths, root_dir, fraction, seed)
    selected_file_counts = _file_counts_by_label(selected_files, root_dir)
    label_names = sorted({_infer_label(path, root_dir) for path in selected_files})
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    np_dtype = np.complex64 if dtype == "complex64" else np.complex128
    file_labels = np.asarray([label_to_id[_infer_label(path, root_dir)] for path in selected_files], dtype=np.int64)
    file_splits = split_indices(file_labels, seed=seed)
    source_out = out_dir / source_id
    source_out.mkdir(parents=True, exist_ok=True)
    split_counts: dict[str, int] = {}
    for split, file_idx in file_splits.items():
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for idx in file_idx:
            path = selected_files[int(idx)]
            label = int(file_labels[int(idx)])
            frames = _read_complex_file_frames(path, np_dtype, frame_length)
            if len(frames) == 0:
                continue
            xs.append(frames)
            ys.extend([label] * len(frames))
        if xs:
            x = np.concatenate(xs, axis=0)
            y = np.asarray(ys, dtype=np.int64)
        else:
            x = np.empty((0, 2, frame_length), dtype=np.float32)
            y = np.empty((0,), dtype=np.int64)
        split_counts[split] = int(len(y))
        np.savez_compressed(source_out / f"{split}.npz", x=x, y=y, source_id=source_id)
    if sum(split_counts.values()) == 0:
        raise ValueError(f"selected files under {root_dir} did not contain complete frames")
    metadata = {
        "source_id": source_id,
        "num_samples": int(sum(split_counts.values())),
        "frame_length": int(frame_length),
        "num_classes": int(len(label_names)),
        "label_names": label_names,
        "splits": split_counts,
        "split_policy": "file_grouped",
        "source_total_files": int(len(paths)),
        "selected_files": int(len(selected_files)),
        "source_file_counts_by_label": source_file_counts,
        "selected_file_counts_by_label": selected_file_counts,
        "requested_fraction": float(fraction),
        "actual_file_fraction": float(len(selected_files) / len(paths)),
    }
    write_json(source_out / "metadata.json", metadata)
    return metadata


def _index_complex_tree_by_frame_regions(
    paths: list[Path],
    root_dir: Path,
    out_dir: Path,
    source_id: str,
    fraction: float,
    frame_length: int,
    seed: int,
    dtype: str,
    source_file_counts: dict[str, int],
) -> dict[str, Any]:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    np_dtype = np.dtype(np.complex64 if dtype == "complex64" else np.complex128)
    label_names = sorted({_infer_label(path, root_dir) for path in paths})
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    split_bounds = {"train": (0.0, 0.70), "val": (0.70, 0.85), "test": (0.85, 1.0)}
    split_x: dict[str, list[np.ndarray]] = {split: [] for split in split_bounds}
    split_y: dict[str, list[np.ndarray]] = {split: [] for split in split_bounds}
    rng = random.Random(seed)
    source_total_frames = 0
    selected_frames = 0

    for path in sorted(paths):
        total_frames = path.stat().st_size // np_dtype.itemsize // frame_length
        if total_frames < 3:
            continue
        source_total_frames += total_frames
        label = label_to_id[_infer_label(path, root_dir)]
        data = np.memmap(path, dtype=np_dtype, mode="r", shape=(total_frames, frame_length))
        for split, (lower, upper) in split_bounds.items():
            region_start = int(total_frames * lower)
            region_end = int(total_frames * upper)
            region_frames = region_end - region_start
            if region_frames <= 0:
                continue
            count = min(region_frames, max(1, int(round(region_frames * fraction))))
            window_start = rng.randint(region_start, region_end - count)
            window = np.asarray(data[window_start : window_start + count])
            iq = np.stack([window.real, window.imag], axis=1).astype(np.float32)
            split_x[split].append(normalize_power(iq))
            split_y[split].append(np.full(count, label, dtype=np.int64))
            selected_frames += count
        del data

    if source_total_frames == 0 or selected_frames == 0:
        raise ValueError(f"binary I/Q files under {root_dir} did not contain enough complete frames")

    source_out = out_dir / source_id
    source_out.mkdir(parents=True, exist_ok=True)
    split_counts: dict[str, int] = {}
    for split in split_bounds:
        if split_x[split]:
            x = np.concatenate(split_x[split], axis=0)
            y = np.concatenate(split_y[split]).astype(np.int64)
            order = np.random.default_rng(seed + len(split)).permutation(len(y))
            x = x[order]
            y = y[order]
        else:
            x = np.empty((0, 2, frame_length), dtype=np.float32)
            y = np.empty((0,), dtype=np.int64)
        split_counts[split] = int(len(y))
        np.savez_compressed(source_out / f"{split}.npz", x=x, y=y, source_id=source_id)

    metadata = {
        "source_id": source_id,
        "num_samples": int(selected_frames),
        "frame_length": int(frame_length),
        "num_classes": int(len(label_names)),
        "label_names": label_names,
        "splits": split_counts,
        "split_policy": "frame_region_grouped",
        "source_total_files": int(len(paths)),
        "selected_files": int(len(paths)),
        "source_file_counts_by_label": source_file_counts,
        "selected_file_counts_by_label": source_file_counts,
        "source_total_frames": int(source_total_frames),
        "source_total_samples": int(source_total_frames),
        "selected_frames": int(selected_frames),
        "requested_fraction": float(fraction),
        "actual_fraction": float(selected_frames / source_total_frames),
        "split_regions": {
            split: {"start_fraction": lower, "end_fraction": upper}
            for split, (lower, upper) in split_bounds.items()
        },
    }
    write_json(source_out / "metadata.json", metadata)
    return metadata


def index_wav_tree(
    root_dir: Path,
    out_dir: Path,
    source_id: str,
    fraction: float,
    frame_length: int,
    seed: int,
    max_files: int | None = None,
) -> dict[str, Any]:
    paths = sorted(root_dir.rglob("*.wav"))
    if max_files is not None:
        paths = paths[:max_files]
    if not paths:
        raise FileNotFoundError(f"no WAV I/Q files found under {root_dir}")
    selected_files = _select_balanced_files(paths, root_dir, fraction, seed)
    source_file_counts = _file_counts_by_label(paths, root_dir)
    selected_file_counts = _file_counts_by_label(selected_files, root_dir)
    label_names = sorted({_infer_label(path, root_dir) for path in selected_files})
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    file_labels = np.asarray([label_to_id[_infer_label(path, root_dir)] for path in selected_files], dtype=np.int64)
    file_splits = split_indices(file_labels, seed=seed)
    source_out = out_dir / source_id
    source_out.mkdir(parents=True, exist_ok=True)
    split_counts: dict[str, int] = {}
    for split, file_idx in file_splits.items():
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for idx in file_idx:
            path = selected_files[int(idx)]
            label = int(file_labels[int(idx)])
            frames = _read_wav_iq_frames(path, frame_length)
            if len(frames) == 0:
                continue
            xs.append(frames)
            ys.extend([label] * len(frames))
        if xs:
            x = np.concatenate(xs, axis=0)
            y = np.asarray(ys, dtype=np.int64)
        else:
            x = np.empty((0, 2, frame_length), dtype=np.float32)
            y = np.empty((0,), dtype=np.int64)
        split_counts[split] = int(len(y))
        np.savez_compressed(source_out / f"{split}.npz", x=x, y=y, source_id=source_id)
    if sum(split_counts.values()) == 0:
        raise ValueError(f"selected WAV files under {root_dir} did not contain complete I/Q frames")
    metadata = {
        "source_id": source_id,
        "num_samples": int(sum(split_counts.values())),
        "frame_length": int(frame_length),
        "num_classes": int(len(label_names)),
        "label_names": label_names,
        "splits": split_counts,
        "split_policy": "file_grouped",
        "source_total_files": int(len(paths)),
        "selected_files": int(len(selected_files)),
        "source_file_counts_by_label": source_file_counts,
        "selected_file_counts_by_label": selected_file_counts,
        "requested_fraction": float(fraction),
        "actual_file_fraction": float(len(selected_files) / len(paths)),
        "file_format": "wav_iq",
    }
    write_json(source_out / "metadata.json", metadata)
    return metadata


def _read_wav_iq_frames(path: Path, frame_length: int) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sampwidth = wav.getsampwidth()
        nframes = wav.getnframes()
        raw = wav.readframes(nframes)
    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        as_i32 = np.frombuffer(raw, dtype="<i4").astype(np.float32)
        data = as_i32 / max(1.0, float(np.max(np.abs(as_i32))))
    else:
        raise ValueError(f"unsupported WAV sample width {sampwidth} in {path}")
    if channels >= 2:
        samples = data.reshape(-1, channels)
        iq = samples[:, :2].T
    else:
        if len(data) < 2:
            return np.empty((0, 2, frame_length), dtype=np.float32)
        usable = data[: len(data) - (len(data) % 2)]
        iq = usable.reshape(-1, 2).T
    frames = iq.shape[1] // frame_length
    if frames == 0:
        return np.empty((0, 2, frame_length), dtype=np.float32)
    x = iq[:, : frames * frame_length].reshape(2, frames, frame_length).transpose(1, 0, 2)
    return normalize_power(x.astype(np.float32))


def _select_balanced_files(
    paths: list[Path],
    root_dir: Path,
    fraction: float,
    seed: int,
    min_per_label_for_splits: int = 3,
) -> list[Path]:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    rng = random.Random(seed)
    by_label: dict[str, list[Path]] = {}
    for path in paths:
        by_label.setdefault(_infer_label(path, root_dir), []).append(path)
    selected: list[Path] = []
    for label in sorted(by_label):
        label_paths = sorted(by_label[label])
        rng.shuffle(label_paths)
        requested = max(1, int(round(len(label_paths) * fraction)))
        if len(label_paths) >= min_per_label_for_splits:
            requested = max(requested, min_per_label_for_splits)
        selected.extend(label_paths[: min(len(label_paths), requested)])
    rng.shuffle(selected)
    return selected


def _file_counts_by_label(paths: list[Path], root_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in paths:
        label = _infer_label(path, root_dir)
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _read_complex_file_frames(path: Path, np_dtype: type[np.complexfloating[Any, Any]], frame_length: int) -> np.ndarray:
    data = np.fromfile(path, dtype=np_dtype)
    frames = len(data) // frame_length
    if frames == 0:
        return np.empty((0, 2, frame_length), dtype=np.float32)
    usable = data[: frames * frame_length].reshape(frames, frame_length)
    iq = np.stack([usable.real, usable.imag], axis=1).astype(np.float32)
    return normalize_power(iq)


def _iter_iq_binary_paths(root_dir: Path) -> Iterable[Path]:
    allowed = {".bin", ".c64", ".cf32", ".sigmf-data", ".dat"}
    for path in root_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in allowed:
            yield path


def _infer_label(path: Path, root_dir: Path) -> str:
    rel = path.relative_to(root_dir)
    if len(rel.parts) > 1:
        for part in rel.parts[:-1]:
            lower = part.lower()
            if lower.startswith(("device", "radio", "node", "class")):
                return part
        return rel.parts[-2]
    stem = path.stem
    for token in stem.replace("-", "_").split("_"):
        lower = token.lower()
        if lower.startswith(("device", "radio", "node", "x310")):
            return token
    return stem.split("_")[0]


def prepare_radioml_pickle(
    archive_path: Path,
    out_dir: Path,
    source_id: str,
    fraction: float,
    frame_length: int,
    seed: int,
) -> dict[str, Any]:
    extract_dir = extract_archive(archive_path, archive_path.parent / "extracted")
    pickle_paths = list(extract_dir.rglob("*.pkl"))
    if not pickle_paths:
        pickle_paths = list(extract_dir.rglob("*.dat"))
    if not pickle_paths:
        raise FileNotFoundError(f"no RadioML pickle found in {extract_dir}")
    with pickle_paths[0].open("rb") as f:
        payload = pickle.load(f, encoding="latin1")
    xs: list[np.ndarray] = []
    labels: list[str] = []
    for key, arr in payload.items():
        mod = str(key[0]) if isinstance(key, tuple) else str(key)
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim != 3:
            continue
        if a.shape[1] == 2:
            iq = a[:, :, :frame_length]
        else:
            iq = np.swapaxes(a[:, :frame_length, :], 1, 2)
        if iq.shape[-1] < frame_length:
            iq = np.pad(iq, ((0, 0), (0, 0), (0, frame_length - iq.shape[-1])))
        xs.append(iq)
        labels.extend([mod] * len(iq))
    label_names = sorted(set(labels))
    y_all = np.asarray([label_names.index(label) for label in labels], dtype=np.int64)
    x_all = normalize_power(np.concatenate(xs, axis=0))
    selected = stratified_indices(y_all, fraction=fraction, seed=seed)
    return write_prepared_splits(
        out_dir,
        source_id,
        x_all[selected],
        y_all[selected],
        label_names,
        seed,
        extra_metadata={
            "source_total_samples": int(len(y_all)),
            "requested_fraction": float(fraction),
            "actual_fraction": float(len(selected) / len(y_all)),
            "split_policy": "sample_stratified",
        },
    )
