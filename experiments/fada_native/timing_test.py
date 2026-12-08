"""Timing test for the release source recipe: 16 versus 64 logical environments.

For each logical-environment count, on the same short configuration:
  * one DAgger collection iteration (student rollout with per-step shadow labels),
  * 100 optimizer updates at the source batch size on the chosen device,
and the projected wall time of the full run (warmup, 30 iterations, selection
rollouts). The collection policy is an untrained initial model, so episodes end
earlier than in a trained run; the projection is an estimate, not a measurement.

Usage:
  JAX_PLATFORMS=cpu python experiments/fada_native/timing_test.py --envs 16 64 --workers 16 --device cuda
"""
from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def peak_rss_gb():
    scale = 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2  # bytes on macOS, KiB on Linux
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / scale
    return round(own, 2), round(children, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="t1")
    parser.add_argument("--envs", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=500)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", default="results/_local/fada_native/timing.json")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    sys.argv = [sys.argv[0]]
    import run_fada_native as N
    import release_source as RS
    from vector_windows import VectorLabels, VectorWindows
    from genedynamics.learning.datasets.transfer.chart import set_observation_chart

    set_observation_chart("task_joint_v1")
    N.ARGS = types.SimpleNamespace(task=args.task, source_dynamics="moderate", interface="task_space",
                                   observation_chart="task_joint_v1", device=args.device, planner_obs_loss_coef=0.0,
                                   train_seed=7, instance=0, source_batch_size=args.batch_size,
                                   teacher_per_mode=2, teacher_val_per_mode=0, workers=args.workers)
    N.R = N.load_base(args.task)
    R = N.R
    R.CONTEXT, R.MEMORY = "memory", "generic"
    root = Path("results/_local/fada_native") / args.task / "timing"
    shutil.rmtree(root, ignore_errors=True)  # scratch directory; cached stages would hide timings
    root.mkdir(parents=True)

    started = time.monotonic()
    with N.source_dynamics_for_collection():
        R.stage_teacher(root, N.ARGS)
    teacher_s = (time.monotonic() - started) / 4
    if R.ACTION_DECODER_FACTORY is not None:
        R.ACTION_DECODER = R.ACTION_DECODER_FACTORY(root)
    rows = R.load_teacher_rows(root, "train")
    if not rows:
        raise RuntimeError("no successful teacher episodes")
    trainer = N.release_trainer(rows)
    policy = root / "timing_policy.pt"
    torch.save(trainer.checkpoint(), policy)
    offline = VectorWindows(rows, history_len=R.HISTORY, pred_horizon_k=R.HORIZON)

    started = time.monotonic()
    seeds, modes = R.eval_seeds(R.SEEDS["select"], 8)
    R.rollout_policy(R.with_decoder(trainer.checkpoint()), "panda", R.SOURCE_MECH, seeds, modes)
    selection_s = time.monotonic() - started

    report = dict(task=args.task, device=args.device, workers=args.workers, threads=args.threads,
                  rollout_steps=args.rollout_steps, batch_size=args.batch_size,
                  teacher_episode_s=round(teacher_s, 2), selection_8_episodes_s=round(selection_s, 1), configs={})
    for envs in args.envs:
        base = R.SEEDS["teacher"] + N.RELEASE_DAGGER_OFFSET  # same block layout as stage_release_dagger
        jobs = [dict(checkpoint_path=str(policy), env_index=env, steps=args.rollout_steps,
                     seed_base=base + env * args.rollout_steps, seed_block=args.rollout_steps,
                     noise_seed=env, sigma=0.05) for env in range(envs)]
        setup = dict(native_dir=str(HERE), task=args.task, observation_chart="task_joint_v1",
                     args=dict(source_dynamics="moderate", interface="task_space"),
                     seeds=dict(R.SEEDS), action_decoder=R.ACTION_DECODER)
        with N.source_dynamics_for_collection():
            results, collect_s = RS.run_jobs(jobs, setup, args.workers)
        groups = [g for r in results for g in r["groups"]]
        real = VectorWindows([g["trajectory"] for g in groups], history_len=R.HISTORY, pred_horizon_k=R.HORIZON)
        shadows = VectorLabels([label for g in groups for label in g["labels"]])
        generator = torch.Generator().manual_seed(0)
        RS.route_bundle(offline, real, shadows, args.batch_size, generator=generator)  # warm caches
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.monotonic()
        for _ in range(args.updates):
            trainer.step(RS.route_bundle(offline, real, shadows, args.batch_size, generator=generator))
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        update_s = (time.monotonic() - started) / args.updates
        iteration_s = collect_s + 1000 * update_s + selection_s
        # Teacher episodes are collected serially by stage_teacher (5 episodes per logical env).
        total_s = 5 * envs * teacher_s + 2000 * update_s + 30 * iteration_s
        controls = int(sum(r["counts"]["student_controls"] for r in results))
        report["configs"][str(envs)] = dict(
            logical_envs=envs, collection_s=round(collect_s, 1), student_controls=controls,
            shadow_branch_controls=int(sum(r["counts"]["shadow_branch_controls"] for r in results)),
            labels=len(shadows), update_s=round(update_s, 3), projected_iteration_min=round(iteration_s / 60, 1),
            projected_total_h=round(total_s / 3600, 2), peak_rss_gb_self_children=peak_rss_gb(),
            data_per_iteration=dict(student_controls=envs * args.rollout_steps,
                                    total_student_controls_30_iterations=30 * envs * args.rollout_steps))
        print(json.dumps({str(envs): report["configs"][str(envs)]}), flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
