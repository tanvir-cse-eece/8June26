#!/usr/bin/env bash
set -euo pipefail

python -m pip install --upgrade pip wheel setuptools
python -m pip install -c constraints.txt -e ".[wandb,archives]"

python - <<'PY'
from importlib import metadata
bad = {"2.6.2", "2.6.3"}
for package in ("lightning", "pytorch-lightning"):
    try:
        version = metadata.version(package)
    except metadata.PackageNotFoundError:
        continue
    print(package, version)
    if version in bad:
        raise SystemExit(f"Refusing to continue: {package} {version} is blocked by the security constraints.")
PY

# Archive support for CommRad .rar on Ubuntu-based Lightning images.
# Prefer unar because some Ubuntu 7z builds cannot decode the archive's RAR method.
if command -v apt-get >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update && sudo apt-get install -y unar p7zip-full unrar-free || \
      echo "Warning: could not install archive helpers with apt-get. CommRad RAR extraction may require manual unar/7z setup."
  else
    apt-get update && apt-get install -y unar p7zip-full unrar-free || \
      echo "Warning: could not install archive helpers with apt-get. CommRad RAR extraction may require manual unar/7z setup."
  fi
fi

REQUIRE_CUDA="${REQUIRE_CUDA:-1}" python - <<'PY'
import os
import torch
print("torch", torch.__version__)
available = torch.cuda.is_available()
print("cuda available", available)
if not available and os.environ.get("REQUIRE_CUDA", "1") == "1":
    raise SystemExit("CUDA is not available. Select a Lightning AI Studio/Job with an NVIDIA L4 GPU.")
if available:
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        print("gpu", idx, props.name, "memory_gb", round(props.total_memory / 1024**3, 2))
PY
