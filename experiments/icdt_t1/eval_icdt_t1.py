"""Evaluate Hector's archived T1 ICDT actors under the local FADA protocol.

Uses the checkpoint handoff extracted at
results/_shared/icdt-obstacle-checkpoints-20261129/ (payload/ kept intact). Actor
construction follows the handoff's check_icdt_checkpoints.py: hashes are verified,
weights are loaded with weights_only=True, and source-episode paths are rebased in
memory only. Episodes use the same target seeds, modes and mechanisms as
experiments/fada_t1 (target_eval block 21500000, modes alternating 0/1, xArm7
nominal and shifted).

Rows:
  icdt <instance>  : PublicPlannedObstacleDenseActor (ours_gated_v2 residual transport)
  path_base        : the actor's own base controller alone (PublicObstaclePathPolicy on
                     the archived known-body path), i.e. without the learned residual

Usage:
  JAX_PLATFORMS=cpu python experiments/icdt_t1/eval_icdt_t1.py --instances instance_01 --episodes 32
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "results/_shared/icdt-obstacle-checkpoints-20261129"
PAYLOAD = BUNDLE / "payload"
sys.path.insert(0, str(REPO / "experiments/fada_t1"))
import run_fada_t1 as R  # noqa: E402  (seeds and mechanisms of the FADA protocol)

from genedynamics.envs.adapters.transfer_task import instantiate_task  # noqa: E402
from genedynamics.solvers.single.cross_ebdm.learning.diffusion_transport import (  # noqa: E402
    VERSION as DIFFUSION_VERSION, PublicTaskDiffusionTransport,
)
from genedynamics.solvers.single.cross_ebdm.learning.skill_bank import PublicSkillBank  # noqa: E402
from genedynamics.solvers.single.cross_ebdm.learning.task_response import PublicTaskIssuedResponseEnsemble  # noqa: E402
from genedynamics.solvers.single.cross_ebdm.learning.task_transport import PublicTaskResidualTransport  # noqa: E402
from genedynamics.tasks.transfer.controllers.cross_ebdm.obstacle_planned import PublicPlannedObstacleDenseActor  # noqa: E402
from genedynamics.tasks.transfer.controllers.obstacle_path import PublicObstaclePathPolicy  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_payload():
    rows = json.loads((BUNDLE / "dependency_manifest.json").read_text())["files"]
    verified = {}
    for row in rows:
        rel = Path(row["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"unsafe path {rel}")
        if digest(PAYLOAD / rel) != row["sha256"]:
            raise ValueError(f"hash mismatch {rel}")
        verified[str(rel)] = row["sha256"]
    return verified


def resolver(verified):
    def resolve(pointer):
        original = Path(pointer["path"])
        if original.is_absolute():
            original = Path(*original.parts[original.parts.index("results"):])
        if verified.get(str(original)) != pointer["sha256"]:
            raise ValueError(f"pointer not in verified payload: {original}")
        return PAYLOAD / original
    return resolve


def load_instance(artifacts, resolve, source_entries, instance):
    payload = torch.load(resolve(artifacts["policy_sets"]["cross_ebdm"][instance]), map_location="cpu", weights_only=True)
    kind = PublicTaskDiffusionTransport if payload.get("version") == DIFFUSION_VERSION else PublicTaskResidualTransport
    policy = kind.from_checkpoint(payload, "cpu").eval()
    response = PublicTaskIssuedResponseEnsemble.from_checkpoint(
        torch.load(resolve(artifacts["response_models"][instance]), map_location="cpu", weights_only=True), "cpu").eval()
    bank = PublicSkillBank(source_entries, response.spec, task="T1")
    return policy, bank


def run_episode(make_policy, mechanism, seed, mode):
    task = instantiate_task("T1", robot="xarm7", mechanism_spec=mechanism, seed=seed, history_len=R.HISTORY)
    task.reset((seed,), seed=seed)
    task.set_modes(mode)
    policy = make_policy(task.spec, mode)
    while task.state.status[0] == 0:
        action = np.asarray(policy.act(task.observe()), dtype=np.float32).reshape(1, 13)
        task.step(action)
    evaluation = task.evaluate()
    return list(evaluation["outcomes"])[0], getattr(policy, "fallback_controls", 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", nargs="+", default=["instance_01"])
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--mechanisms", nargs="+", default=["nominal", "shifted"])
    parser.add_argument("--no-path-base", action="store_true")
    parser.add_argument("--seed-base", type=int, default=None,
                        help="first evaluation seed (default: the FADA protocol target_eval block; "
                             "21900000 is the fresh T1 test block of experiments/fada_native)")
    parser.add_argument("--output", default="results/_local/icdt_t1/summary.json")
    args = parser.parse_args()
    torch.set_num_threads(2)

    verified = verified_payload()
    resolve = resolver(verified)
    binding = json.loads((PAYLOAD / "configs/arm/obstacle_transfer/protocol/actor_bindings.json").read_text())
    artifacts = binding["artifacts"]
    source_manifest = json.loads(resolve(artifacts["source_manifest"]).read_text())
    source_entries = [dict(row, path=str(resolve(row))) for row in source_manifest["entries"]]
    path = artifacts["known_body_path"]
    max_distance = float(artifacts.get("maximum_query_distance", 5.0))
    seeds, modes = R.eval_seeds(R.SEEDS["target_eval"] if args.seed_base is None else args.seed_base, args.episodes)

    rows = {}
    if not args.no_path_base:
        rows["path_base (no learned residual)"] = lambda spec, mode: PublicObstaclePathPolicy(spec, modes=[mode], path=path)
    for instance in args.instances:
        policy, bank = load_instance(artifacts, resolve, source_entries, instance)
        rows[f"icdt {instance}"] = (lambda p, b: lambda spec, mode: PublicPlannedObstacleDenseActor(
            spec, p, b, mode=mode, device="cpu", path=path, maximum_query_distance=max_distance))(policy, bank)

    table = {}
    for mech_name in args.mechanisms:
        mechanism = R.TARGET_MECHS[mech_name]
        table[mech_name] = {}
        for name, make in rows.items():
            started = time.time()
            outcomes, per_mode, fallback = {}, {0: 0, 1: 0}, 0
            for seed, mode in zip(seeds, modes):
                outcome, fb = run_episode(make, mechanism, seed, mode)
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
                per_mode[mode] += outcome == "success"
                fallback += fb
            successes = outcomes.get("success", 0)
            table[mech_name][name] = dict(successes=successes, requested=len(seeds), outcomes=outcomes,
                                          per_mode={f"mode_{m}": per_mode[m] / modes.count(m) for m in (0, 1)},
                                          fallback_controls=fallback)
            print(f"{time.strftime('%H:%M:%S')} [icdt-eval] xarm7 {mech_name:8s} {name:32s} {successes}/{len(seeds)} "
                  f"{outcomes} per_mode={table[mech_name][name]['per_mode']} ({time.time() - started:.0f}s)", flush=True)
    out = REPO / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(seeds=seeds, modes=modes, protocol="experiments/fada_t1 target_eval",
                                   bundle="icdt-obstacle-checkpoints-20261129", table=table), indent=2) + "\n")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
