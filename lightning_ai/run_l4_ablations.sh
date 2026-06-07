#!/usr/bin/env bash
set -euo pipefail

SOURCES="${SOURCES:-rff_impairments_2026,inria_pla_2026,commrad_rf_2024}"
RAW_DIR="${RAW_DIR:-data/raw}"
FRAME_LENGTH="${FRAME_LENGTH:-1024}"
SEED="${SEED:-42}"
SOURCE_CONFIG="${SOURCE_CONFIG:-configs/sources.yaml}"
FRACTIONS="${FRACTIONS:-0.01 0.05 0.10}"
CONFIGS="${CONFIGS:-configs/l4_10percent.yaml configs/baseline_cnn_l4.yaml}"
FRACTION_TOLERANCE="${FRACTION_TOLERANCE:-0.03}"

mkdir -p outputs
LOG_PATH="${LOG_PATH:-outputs/l4_ablations_run_$(date -u +%Y%m%dT%H%M%SZ).log}"
exec > >(tee -a "${LOG_PATH}") 2>&1
echo "Logging to ${LOG_PATH}"

bash lightning_ai/setup_l4.sh
rfml env-report --output outputs/env_report.json
rfml preflight \
  --source-config "${SOURCE_CONFIG}" \
  --sources "${SOURCES}" \
  --raw-dir "${RAW_DIR}" \
  --output outputs/preflight_report.json \
  --require-cuda

for FRACTION in ${FRACTIONS}; do
  TAG="$(python - "${FRACTION}" <<'PY'
import sys
value = float(sys.argv[1])
print(f"{int(round(value * 100)):02d}pct")
PY
)"
  PROCESSED_DIR="data/processed/multisource_${TAG}"
  rfml prepare \
    --sources "${SOURCES}" \
    --source-config "${SOURCE_CONFIG}" \
    --raw-dir "${RAW_DIR}" \
    --processed-dir "${PROCESSED_DIR}" \
    --fraction "${FRACTION}" \
    --frame-length "${FRAME_LENGTH}" \
      --seed "${SEED}"
  rfml inspect-data --data-dir "${PROCESSED_DIR}" | tee "${PROCESSED_DIR}/inspect_data.json"
  rfml validate-data \
    --data-dir "${PROCESSED_DIR}" \
    --source-config "${SOURCE_CONFIG}" \
    --expected-fraction "${FRACTION}" \
    --fraction-tolerance "${FRACTION_TOLERANCE}" \
    --min-sources 3 \
    --output "${PROCESSED_DIR}/validate_data.json"

  for CONFIG in ${CONFIGS}; do
    MODEL_TAG="$(basename "${CONFIG}" .yaml)"
    TUNE_DIR="outputs/batch_tune_${MODEL_TAG}_${TAG}"
    OUTPUT_DIR="outputs/${MODEL_TAG}_${TAG}"
    rfml tune-batch --config "${CONFIG}" --data-dir "${PROCESSED_DIR}" --output-dir "${TUNE_DIR}"
    BATCH_SIZE="$(python - "${TUNE_DIR}/batch_tuning.json" <<'PY'
import json
import sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text())
value = payload.get("recommended_batch_size")
if not value:
    raise SystemExit("batch tuning did not find a safe batch size")
print(value)
PY
)"
    rfml train \
      --config "${CONFIG}" \
      --data-dir "${PROCESSED_DIR}" \
      --output-dir "${OUTPUT_DIR}" \
      --batch-size "${BATCH_SIZE}"
    rfml verify-results \
      --output-dir "${OUTPUT_DIR}" \
      --require-cuda \
      --require-l4 \
      --batch-tuning "${TUNE_DIR}/batch_tuning.json"
  done
done

rfml collect-results --outputs-dir outputs --output paper/ablation_results.csv
