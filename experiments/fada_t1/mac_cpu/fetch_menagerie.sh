#!/usr/bin/env bash
# Sparse checkout of the pinned mujoco_menagerie submodule commit, limited to the
# robots the transfer tasks use (Panda, xArm7, UR5e, Go2, Z1).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
DEST="$ROOT/third_party/mujoco_menagerie"
PIN="$(git -C "$ROOT" ls-tree HEAD third_party/mujoco_menagerie | awk '{print $3}')"
echo "==> Pinned commit: $PIN"

rmdir "$DEST" 2>/dev/null || true
git clone --progress --filter=blob:none --no-checkout --sparse \
  https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
cd "$DEST"
git sparse-checkout set franka_emika_panda ufactory_xarm7 universal_robots_ur5e unitree_go2 unitree_z1
git -c advice.detachedHead=false checkout --progress "$PIN"
echo "==> Checked out: $(git rev-parse HEAD)"
du -sh "$DEST"
ls "$DEST"
