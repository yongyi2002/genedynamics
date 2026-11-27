#!/usr/bin/env bash
# Local macOS (arm64, CPU-only) environment for genedynamics / ICDT.
# Mirrors docs/development/icdt-cold-start/environments/baseline_tasks_torch.requirements.txt
# with CUDA-only packages removed and torch switched to the CPU/macOS wheel.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
ENV_DIR="$ROOT/.runtime/mac_cpu/venv"
SRC_REQ="$ROOT/docs/development/icdt-cold-start/environments/baseline_tasks_torch.requirements.txt"
MAC_REQ="$ROOT/experiments/fada_t1/mac_cpu/requirements.mac.txt"

echo "==> [1/4] Writing macOS requirements to $MAC_REQ"
grep -v -E '^(nvidia-|triton==)' "$SRC_REQ" | sed -e 's/^torch==2.5.1+cu124$/torch==2.5.1/' > "$MAC_REQ"
echo "    $(wc -l < "$MAC_REQ") packages"

echo "==> [2/4] Creating Python 3.12 venv at $ENV_DIR"
uv venv --python 3.12 "$ENV_DIR"

echo "==> [3/4] Installing pinned packages (this can take a few minutes)"
VIRTUAL_ENV="$ENV_DIR" uv pip install -r "$MAC_REQ"

echo "==> [4/4] Installing genedynamics in editable mode (no deps)"
VIRTUAL_ENV="$ENV_DIR" uv pip install -e "$ROOT" --no-deps

"$ENV_DIR/bin/python" - <<'PY'
import sys, torch, mujoco, jax, numpy, scipy
print("python", sys.version.split()[0])
print("torch", torch.__version__, "| mujoco", mujoco.__version__, "| jax", jax.__version__,
      "| numpy", numpy.__version__, "| scipy", scipy.__version__)
PY
echo "==> Done."
