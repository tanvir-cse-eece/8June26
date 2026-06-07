# Experiment Checklist

Use this checklist before writing the final 4-6 page IEEE manuscript.

## Data

- Confirm `rfml inspect-data` shows exactly the intended real-capture sources.
- Confirm each source has `real_capture: true` in `configs/sources.yaml`.
- Confirm each source metadata file records `requested_fraction: 0.10`.
- For sample-stratified sources, report `actual_fraction`.
- For file-grouped sources, report `actual_file_fraction` and explain that file-level grouping prevents adjacent-frame leakage.
- For one-file-per-class sources, report `actual_fraction` and the `frame_region_grouped` policy: train, validation, and test use disjoint temporal regions of each capture.
- Do not include `radioml2016_10a_zenodo` in the main real-data results. If used, put it in an optional benchmark subsection and label it generated.
- If `mmwave_5g_rff_2026` is enabled, state that the configured run uses the three 20 ms measured files from the 35.9 GB record and samples 10% of extracted I/Q frames.

## L4 GPU

- Save `outputs/env_report.json`.
- Save `outputs/batch_tune/batch_tuning.json`.
- Report the selected batch size, precision, number of workers, and peak memory.
- If tuning selects a lower batch than the default, use the tuned value for all reported runs.

## Metrics

- Use `paper_metrics_summary.json` for the main table.
- Use `classification_report.csv` for per-class precision/recall/F1.
- Use one `confusion_matrix_<source>.csv` per source.
- Keep `predictions.csv` with the archive so figures can be regenerated.

## Paper Claims

- Claim real-data training only for sources marked real-capture.
- Claim "10% data budget" only where metadata proves the actual fraction.
- Claim "L4 optimized" only after batch tuning and environment reports are saved from the Lightning AI L4 run.
- Avoid comparing directly against RadioML-only papers as if datasets are identical. Use them as architectural motivation or optional benchmark context.
