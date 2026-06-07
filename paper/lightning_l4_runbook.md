# Lightning AI L4 Runbook

This checklist is the evidence path for the MARSCON experiment. Do not report final paper numbers until every required artifact below exists from an NVIDIA L4 run.

## Main 10% Run

```bash
bash lightning_ai/run_l4_10pct.sh
```

The script performs:

1. Installs pinned dependencies and rejects compromised Lightning versions `2.6.2` and `2.6.3`.
2. Requires CUDA and confirms the selected GPU in preflight.
3. Downloads the configured real public RF datasets and verifies checksums where available.
4. Prepares exactly requested 10% shards for the default sources, using class-balanced file selection for file-tree datasets.
5. Validates that prepared shards are real-data, multi-source, fraction-tagged, shape-consistent, and non-empty.
6. Adaptively tunes the largest stable batch from real prepared shards before training, including binary refinement below the first failed batch.
7. Trains with `bf16-mixed`, pinned memory, persistent workers, Tensor Cores, `torch.compile`, and the tuned batch size.
8. Exports metrics locally and verifies all required paper artifacts.

## Ablations

```bash
bash lightning_ai/run_l4_ablations.sh
```

This runs the main `ms_rfnet` model and the baseline CNN over 1%, 5%, and 10% real-data budgets, then writes `paper/ablation_results.csv`.

## Required Evidence Before Writing Final Results

- `outputs/preflight_report.json` shows `ok=true`, CUDA available, and the configured public files available.
- `outputs/env_report.json` records package versions and the NVIDIA L4 device.
- `data/processed/multisource_10pct/validate_data.json` confirms at least three real sources and the 10% fraction check.
- `outputs/batch_tune/batch_tuning.json` records the tuned batch size, candidate mode, peak/reserved memory, throughput estimate, precision, and GPU identity.
- `outputs/l4_10pct/run_manifest.json` shows `cuda_available=true` and GPU name containing `L4`.
- `outputs/l4_10pct/run_manifest.json` records the trained batch size and L4 performance flags; it must match the tuned recommendation.
- `outputs/l4_10pct/metrics/paper_metrics_summary.json` contains accuracy, macro-F1, weighted-F1, and support for each source.
- `outputs/l4_10pct/metrics/classification_report.csv`, `predictions.csv`, and `confusion_matrix_<source>.csv` exist.
- `rfml verify-results --output-dir outputs/l4_10pct --require-cuda --require-l4 --batch-tuning outputs/batch_tune/batch_tuning.json` passes.

## Paper Transfer

After the main and ablation runs finish:

```bash
rfml collect-results --outputs-dir outputs --output paper/ablation_results.csv
```

Use `paper/ablation_results.csv` and `outputs/l4_10pct/metrics/paper_metrics_summary.json` to replace the placeholders in `paper/manuscript_draft.tex`. Keep the manuscript blinded for initial MARSCON submission.
