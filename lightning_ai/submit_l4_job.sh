#!/usr/bin/env bash
set -euo pipefail

MODE="${MODE:-main}"
STUDIO="${STUDIO:?Set STUDIO to your Lightning Studio name or id}"
TEAMSPACE="${TEAMSPACE:-}"
SOURCES_ARG=()
if [[ -n "${SOURCES:-}" ]]; then
  SOURCES_ARG=(--sources "${SOURCES}")
fi
TEAMSPACE_ARG=()
if [[ -n "${TEAMSPACE}" ]]; then
  TEAMSPACE_ARG=(--teamspace "${TEAMSPACE}")
fi

python -m pip install -U lightning-sdk
python lightning_ai/submit_l4_job.py \
  --mode "${MODE}" \
  --studio "${STUDIO}" \
  "${TEAMSPACE_ARG[@]}" \
  "${SOURCES_ARG[@]}"

