"""Re-evaluate the original local FADA T1 recipe (run v3) on the fresh T1 test seeds.

This is the "current FADA" comparison row: same checkpoints as experiments/fada_t1
(v3 source round 24 and its full/LoRA adaptations), evaluated on the test block used
by experiments/fada_native so every row of the T1 table shares one test set.

Usage:
  JAX_PLATFORMS=cpu python experiments/fada_native/eval_legacy_t1.py --episodes 32
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/fada_t1"))
sys.path.insert(0, str(REPO / "experiments/fada_native"))
import run_fada_t1 as R  # noqa: E402
from run_fada_native import TEST_SEED_BASE  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="v3")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--budgets", type=int, nargs="+", default=[30, 60, 120])
    parser.add_argument("--output", default="results/_local/fada_native/t1/legacy_v3_test.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    R.CONTEXT = "memory"
    root = REPO / "results/_local/fada_t1" / args.run
    seeds, modes = R.eval_seeds(TEST_SEED_BASE["t1"], args.episodes)
    checkpoints = {"FADA source student, 0 s": root / "dagger/round24/checkpoint.pt"}
    for budget in args.budgets:
        for method in ("lora", "full"):
            checkpoints[f"FADA {method}, {budget} s"] = None  # filled per mechanism below
    table = {}
    for mech_name, mechanism in R.TARGET_MECHS.items():
        table[mech_name] = {}
        for name in checkpoints:
            if name.endswith("0 s") and "source" in name:
                path = checkpoints[name]
            else:
                method, budget = name.split()[1].rstrip(","), name.split()[2]
                path = root / "adapt" / f"{mech_name}_{budget}s_{method}" / "checkpoint.pt"
            row = R.rollout_policy(torch.load(path, weights_only=False), "xarm7", mechanism, seeds, modes)
            table[mech_name][name] = dict(successes=row["successes"], requested=row["requested_episodes"],
                                          outcomes=row["outcomes"], per_mode=R.per_mode(row))
            R.log(f"[legacy {args.run}] test xarm7 {mech_name:8s} {name:28s} {row['successes']}/{len(seeds)} {row['outcomes']}")
    out = REPO / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    R.write_json(out, dict(run=args.run, split="test", seeds=seeds, modes=modes, table=table))
    R.log(f"wrote {args.output}")


if __name__ == "__main__":
    main()
