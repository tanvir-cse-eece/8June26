# MARSCON 2026 Research Brief

## Working Title

Source-Aware Multi-Dataset Deep Learning for Communication Signal Classification Under a 10% Real-I/Q Data Budget

## Fit To MARSCON

The official IEEE MARSCON 2026 page lists 5G/6G, IoT, wireless communication systems, RF systems, radar, satellite technologies, RFID, and sensors among its technical areas. The page also states a final paper submission deadline of 08 June 2026, notification on 08 July 2026, camera-ready submission on 19 July 2026, and conference dates of 13-14 August 2026 at AUST, Dhaka.

## Research Claim

A compact multi-scale temporal RF encoder can learn reusable representations across heterogeneous real I/Q communication-signal datasets when trained on only 10% of each source, provided that source-specific heads are used to avoid mixing incompatible label spaces.

## Data Policy

This codebase does not synthesize training or test data. The default sources are public real-capture I/Q datasets:

- Zenodo 19481618, RF fingerprint classification with hardware impairments, published 09 April 2026.
- Zenodo 18268648, INRIA raw I/Q physical-layer authentication dataset, published January 2026.
- Zenodo 14192970, CommRad RF communication-radio baseband `.wav` recordings with hierarchical radio labels, published November 2024.
- Mendeley 10.17632/tjzsbph49x.2, real-world multipath AMR dataset, published 22 January 2026, optional because public file metadata may require OAuth.
- Zenodo 18481702, measured 60 GHz 5G mmWave RF fingerprinting data published 04 February 2026, optional because the full record is 35.9 GB; the config uses the three 20 ms measured transmitter files by default.

RadioML 2016.10A is kept as a disabled benchmark adapter because it is a generated public benchmark rather than a real-capture dataset.

## Proposed Method

The model uses a shared I/Q temporal encoder with parallel convolution kernels, residual temporal blocks, squeeze/excitation gating, and attention pooling. Each source has a separate classification head, so modulation classes, device IDs, and source-specific labels are evaluated honestly without forcing false class equivalence.

This design is motivated by recent AMR work using cross-attention and contrastive learning for low-SNR robustness, limited-label reconstruction objectives, and diverse multi-scale feature extraction. The present codebase keeps the core contribution practical: reproducible 10% real-I/Q training across heterogeneous sources with honest source-aware evaluation.

## Main Experiments

1. Train each dataset independently with exactly 10% stratified train/validation/test sampling.
2. Train the multi-source encoder with source-specific heads on the union of the 10% subsets.
3. Compare source-aware multi-dataset training versus single-source training.
4. Report accuracy, macro-F1, per-source confusion matrices, parameter count, throughput, and L4 GPU memory utilization.
5. Include a low-data ablation at 1%, 5%, and 10% if time permits.

## Expected Contribution

- A reproducible 10% real-I/Q data pipeline across multiple communication-signal datasets.
- A Lightning AI L4-optimized training recipe with large batches and mixed precision.
- A practical source-aware RF classifier design suitable for heterogeneous real-world RFML sources.
- Optional expansion to a 2026 measured 5G/mmWave RF fingerprinting source, aligned with MARSCON RF systems and 5G/6G tracks.

## Risk Notes

- CommRad archive parsing depends on the extracted file layout. The code indexes common binary, CSV, NumPy, HDF5, and SigMF-like files, but the first Lightning run should verify label inference against the extracted directory names.
- Mendeley may require OAuth for automated download. The adapter is included, but it should not be the only dataset source.
- A publishable paper still needs final experiment results, tables, and IEEE-format writing after the L4 run completes.

## Files To Fill After L4 Run

- `paper/results_table_template.csv`
- `outputs/l4_10pct/metrics/paper_metrics_summary.json`
- `outputs/l4_10pct/metrics/classification_report.csv`
- `outputs/l4_10pct/metrics/confusion_matrix_<source>.csv`
- `outputs/batch_tune/batch_tuning.json`
- `outputs/env_report.json`
