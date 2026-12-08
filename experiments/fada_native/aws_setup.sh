#!/usr/bin/env bash
# Linux (x86_64) environment for the native FADA runs on a fresh cloud instance.
# Same pinned package list as the local macOS venv
# (docs/development/icdt-cold-start/environments/baseline_tasks_torch.requirements.txt);
# on Linux the CUDA wheels in that list install as they are.
# Run from the repository root: bash experiments/fada_native/aws_setup.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_DIR="$ROOT/.runtime/linux/venv"
REQ="$ROOT/docs/development/icdt-cold-start/environments/baseline_tasks_torch.requirements.txt"

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> [1/4] Python 3.12 venv at $ENV_DIR"
uv venv --python 3.12 "$ENV_DIR"

echo "==> [2/4] Pinned packages"
VIRTUAL_ENV="$ENV_DIR" uv pip install -r "$REQ" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu124
VIRTUAL_ENV="$ENV_DIR" uv pip install -e "$ROOT" --no-deps

echo "==> [3/4] MuJoCo Menagerie (pinned submodule commit, transfer-task robots only)"
DEST="$ROOT/third_party/mujoco_menagerie"
PIN="$(git -C "$ROOT" ls-tree HEAD third_party/mujoco_menagerie | awk '{print $3}')"
if [ ! -d "$DEST/franka_emika_panda" ]; then
  rmdir "$DEST" 2>/dev/null || true
  git clone --filter=blob:none --no-checkout --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
  git -C "$DEST" sparse-checkout set franka_emika_panda ufactory_xarm7 universal_robots_ur5e unitree_go2 unitree_z1
  git -C "$DEST" -c advice.detachedHead=false checkout "$PIN"
fi

echo "==> [4/4] Official FADA release (pinned) for reference"
if [ ! -d "$ROOT/baselines/FADA" ]; then
  git clone https://github.com/LeCAR-Lab/FADA.git "$ROOT/baselines/FADA"
  git -C "$ROOT/baselines/FADA" -c advice.detachedHead=false checkout 290b3a9
fi

"$ENV_DIR/bin/python" - <<'PY'
import os, sys, torch, mujoco, numpy
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| mujoco", mujoco.__version__, "| numpy", numpy.__version__, "| cpus", os.cpu_count())
PY
echo "==> Done. Use: JAX_PLATFORMS=cpu $ENV_DIR/bin/python ..."
