from __future__ import annotations

import json
from pathlib import Path

from .config import write_json
from .data_sources import (
    SourceSpec,
    download_mendeley_files,
    download_zenodo_files,
    extract_archive,
    index_complex_tree,
    index_wav_tree,
    load_source_specs,
    prepare_hdf5_amr,
    prepare_iq_csv,
    prepare_mat_iq_files,
    prepare_radioml_pickle,
)


def prepare_sources(
    source_ids: list[str],
    source_config: Path,
    raw_dir: Path,
    processed_dir: Path,
    fraction: float,
    frame_length: int,
    seed: int,
    max_rows: int | None = None,
    force_download: bool = False,
    skip_download: bool = False,
) -> None:
    specs = load_source_specs(source_config)
    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "fraction": fraction,
        "frame_length": frame_length,
        "seed": seed,
        "sources": {},
    }
    for source_id in source_ids:
        if source_id not in specs:
            raise KeyError(f"unknown source id {source_id}. Available: {', '.join(sorted(specs))}")
        spec = specs[source_id]
        if not spec.real_capture and not source_id.startswith("radioml"):
            raise RuntimeError(f"{source_id} is not marked as real_capture")
        print(f"[prepare] {source_id}: {spec.title}")
        raw_paths = _ensure_raw(spec, raw_dir, force_download=force_download, skip_download=skip_download)
        source_meta = _prepare_one(
            spec=spec,
            raw_paths=raw_paths,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            fraction=fraction,
            frame_length=frame_length,
            seed=seed,
            max_rows=max_rows,
        )
        source_meta.update(
            {
                "title": spec.title,
                "doi": spec.payload.get("doi"),
                "license": spec.payload.get("license"),
                "real_capture": spec.real_capture,
                "parser": spec.parser,
            }
        )
        source_metadata_path = processed_dir / source_id / "metadata.json"
        if source_metadata_path.exists():
            write_json(source_metadata_path, source_meta)
        metadata["sources"][source_id] = source_meta
    write_json(processed_dir / "dataset_metadata.json", metadata)
    print(json.dumps(metadata, indent=2))


def _ensure_raw(
    spec: SourceSpec,
    raw_dir: Path,
    force_download: bool,
    skip_download: bool,
) -> list[Path]:
    source_dir = raw_dir / spec.source_id
    if skip_download:
        return [source_dir / file_spec["key"] for file_spec in spec.files]
    if spec.kind == "zenodo":
        return download_zenodo_files(spec, raw_dir, force=force_download)
    if spec.kind == "mendeley":
        return download_mendeley_files(spec, raw_dir, force=force_download)
    return [source_dir / file_spec["key"] for file_spec in spec.files]


def _prepare_one(
    spec: SourceSpec,
    raw_paths: list[Path],
    raw_dir: Path,
    processed_dir: Path,
    fraction: float,
    frame_length: int,
    seed: int,
    max_rows: int | None,
) -> dict[str, object]:
    parser = spec.parser
    if parser == "iq_csv":
        csv_path = _first_existing(raw_paths, suffix=".csv")
        return prepare_iq_csv(
            csv_path=csv_path,
            out_dir=processed_dir,
            source_id=spec.source_id,
            fraction=fraction,
            frame_length=frame_length,
            seed=seed,
            max_rows=max_rows,
        )
    if parser == "complex64_tree":
        root = _extract_or_dir(raw_paths[0], raw_dir / spec.source_id / "extracted")
        return index_complex_tree(
            root_dir=root,
            out_dir=processed_dir,
            source_id=spec.source_id,
            fraction=fraction,
            frame_length=frame_length,
            seed=seed,
        )
    if parser == "complex_tree_or_csv":
        root = _extract_or_dir(raw_paths[0], raw_dir / spec.source_id / "extracted")
        csvs = list(root.rglob("*.csv"))
        if csvs:
            return prepare_iq_csv(csvs[0], processed_dir, spec.source_id, fraction, frame_length, seed, max_rows)
        wavs = list(root.rglob("*.wav"))
        if wavs:
            return index_wav_tree(root, processed_dir, spec.source_id, fraction, frame_length, seed)
        return index_complex_tree(root, processed_dir, spec.source_id, fraction, frame_length, seed)
    if parser == "radioml_pickle":
        return prepare_radioml_pickle(raw_paths[0], processed_dir, spec.source_id, fraction, frame_length, seed)
    if parser == "hdf5_amr":
        root = _hdf5_root(raw_paths, raw_dir / spec.source_id)
        return prepare_hdf5_amr(root, processed_dir, spec.source_id, fraction, frame_length, seed, max_rows)
    if parser == "mat_iq_files":
        mat_paths = [path for path in raw_paths if path.suffix.lower() == ".mat"]
        return prepare_mat_iq_files(mat_paths, processed_dir, spec.source_id, fraction, frame_length, seed, max_rows)
    raise RuntimeError(f"parser {parser!r} is not implemented for {spec.source_id}")


def _first_existing(paths: list[Path], suffix: str) -> Path:
    for path in paths:
        if path.exists() and path.suffix.lower() == suffix:
            return path
    raise FileNotFoundError(f"no {suffix} file exists among: {paths}")


def _extract_or_dir(path: Path, dest: Path) -> Path:
    if path.is_dir():
        return path
    if not path.exists():
        raise FileNotFoundError(path)
    return extract_archive(path, dest)


def _hdf5_root(raw_paths: list[Path], source_dir: Path) -> Path:
    if not raw_paths:
        return source_dir
    if len(raw_paths) == 1 and raw_paths[0].suffix.lower() in {".h5", ".hdf5"}:
        return raw_paths[0]
    archives = [path for path in raw_paths if "".join(path.suffixes).lower().endswith((".zip", ".tar.gz", ".tgz", ".tar.bz2", ".rar"))]
    if archives:
        return extract_archive(archives[0], source_dir / "extracted")
    return source_dir
