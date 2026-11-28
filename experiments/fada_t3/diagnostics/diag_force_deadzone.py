"""Diagnostic: does the repository's force deadzone decoder unblock a T3 source checkpoint?

Loads a DAgger checkpoint, attaches the policy-owned `source_gap_off_deadzone`
decoder (threshold = half the smallest positive teacher force), and replays the
selection seeds on Panda with and without it.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_fada_t3 as T3  # noqa: E402

T3.configure()
R = T3.base
root = Path("results/_local/fada_t3") / sys.argv[1]
round_index = int(sys.argv[2])
torch.set_num_threads(4)

teacher = [np.load(r["path"])["actions"][:, 12] for r in R.read_json(root / "teacher/summary.json")["episodes"]
           if r["split"] == "train" and r["success"]]
values = np.unique(np.round(np.concatenate(teacher).astype(np.float64), 6))
positive = values[values > 0]
decoder = dict(kind="source_gap_off_deadzone", values_N=values.tolist(), threshold_N=float(positive.min()) / 2)
print("teacher force support:", values.tolist(), "-> threshold", decoder["threshold_N"], flush=True)

checkpoint = torch.load(root / f"dagger/round{round_index}/checkpoint.pt", weights_only=False)
seeds, modes = R.eval_seeds(R.SEEDS["select"], 8)
plain = R.rollout_policy(checkpoint, "panda", R.SOURCE_MECH, seeds, modes)
print(f"round {round_index} continuous13D     : {plain['successes']}/8 {plain['outcomes']}", flush=True)
checkpoint.setdefault("genedynamics_task_adapter", {})["action_decoder"] = decoder
gated = R.rollout_policy(checkpoint, "panda", R.SOURCE_MECH, seeds, modes)
print(f"round {round_index} force deadzone    : {gated['successes']}/8 {gated['outcomes']} {R.per_mode(gated)}", flush=True)
