$ErrorActionPreference = "Stop"

$DefaultPython = "C:\Users\TanvirH\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$Py = if ($env:PYTHON) { $env:PYTHON } elseif (Test-Path $DefaultPython) { $DefaultPython } else { "python" }
$PathSep = [System.IO.Path]::PathSeparator
$env:PYTHONPATH = (Resolve-Path "src").Path + $PathSep + (Resolve-Path "tests").Path

function Assert-LastExit {
  param([string]$Step)
  if ($LASTEXITCODE -ne 0) {
    throw "$Step failed with exit code $LASTEXITCODE"
  }
}

Write-Host "Using Python: $Py"
& $Py -m compileall src tests
Assert-LastExit "compileall"

@'
from pathlib import Path
from tempfile import TemporaryDirectory

from test_data_sources import (
    test_frames_from_iq_like_array_handles_complex_mat_series,
    test_index_wav_tree_file_grouped_metadata,
    test_prepare_iq_csv_records_fraction_metadata,
    test_stratified_indices_keeps_each_class,
)
from test_reporting import (
    test_validate_prepared_data_accepts_real_fractioned_shards,
    test_verify_results_accepts_complete_metric_artifacts,
)

test_stratified_indices_keeps_each_class()
test_frames_from_iq_like_array_handles_complex_mat_series()
with TemporaryDirectory() as tmp:
    test_prepare_iq_csv_records_fraction_metadata(Path(tmp))
with TemporaryDirectory() as tmp:
    test_index_wav_tree_file_grouped_metadata(Path(tmp))
with TemporaryDirectory() as tmp:
    test_verify_results_accepts_complete_metric_artifacts(Path(tmp))
with TemporaryDirectory() as tmp:
    test_validate_prepared_data_accepts_real_fractioned_shards(Path(tmp))
print("manual unit tests passed")
'@ | & $Py -
Assert-LastExit "manual unit tests"

& $Py -m rfml_l4.cli prepare `
  --sources rff_impairments_2026 `
  --source-config configs/sources.yaml `
  --raw-dir data/raw `
  --processed-dir data/processed/local_smoke_full10pct `
  --fraction 0.10 `
  --frame-length 128 `
  --seed 42 `
  --skip-download
Assert-LastExit "prepare local smoke data"

& $Py -m rfml_l4.cli inspect-data --data-dir data/processed/local_smoke_full10pct
Assert-LastExit "inspect local smoke data"
& $Py -m rfml_l4.cli validate-data `
  --data-dir data/processed/local_smoke_full10pct `
  --source-config configs/sources.yaml `
  --expected-fraction 0.10 `
  --fraction-tolerance 0.015 `
  --min-sources 1 `
  --output outputs/local_validate_data.json
Assert-LastExit "validate local smoke data"
& $Py -m rfml_l4.cli preflight `
  --source-config configs/sources.yaml `
  --sources rff_impairments_2026 `
  --raw-dir data/raw `
  --output outputs/local_offline_preflight_report.json `
  --offline
Assert-LastExit "offline preflight"
& $Py -m rfml_l4.cli env-report --output outputs/local_env_report.json
Assert-LastExit "environment report"

Write-Host "Local smoke test passed."
