"""Record one closed-loop FADA episode and render it as a GIF, for any of T1-T4.

The student acts alone (no teacher). The episode is saved in the repository's
episode format, wrapped into the renderer's evidence schema, and rendered with
genedynamics.tasks.transfer.visualization (which replays recorded joint states and
never advances physics).

Usage:
  JAX_PLATFORMS=cpu python experiments/fada_t1/make_gif.py --task t3 \
      --checkpoint results/_local/fada_t3/v1/dagger/round24/checkpoint.pt \
      --robot xarm7 --mechanism nominal --mode 0 --seed 23700000 \
      --title "T3 FADA on xArm7" --output results/_local/media/t3_xarm7.gif
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent


def load_task_module(task):
    """Import the task entry point and apply its hooks to the shared pipeline."""
    if task == "t1":
        sys.path.insert(0, str(HERE))
        import run_fada_t1 as base
        base.CONTEXT = "memory"
        return base
    path = EXPERIMENTS / f"fada_{task}" / f"run_fada_{task}.py"
    spec = importlib.util.spec_from_file_location(f"run_fada_{task}", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    module.configure()
    base = sys.modules["run_fada_t1"]
    base.CONTEXT = "memory"
    return base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("t1", "t2", "t3", "t4"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--mechanism", choices=("source", "nominal", "shifted"), default="nominal")
    parser.add_argument("--mode", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(4)

    base = load_task_module(args.task)
    sys.path.insert(0, str(HERE))
    import visualize  # noqa: F401  (applies the Panda visual-mesh donor patch)
    from genedynamics.envs.adapters.transfer_task import instantiate_task
    from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy, save_source_episode
    from genedynamics.solvers.single.fada.learning.task_training import portable_history
    from genedynamics.tasks.transfer import episode as episode_module
    from genedynamics.tasks.transfer.visualization import render_episode_evidence

    mechanism = base.SOURCE_MECH if args.mechanism == "source" else base.TARGET_MECHS[args.mechanism]
    task = instantiate_task(base.TASK, robot=args.robot, mechanism_spec=mechanism, seed=args.seed,
                            history_len=base.HISTORY)
    task.reset((args.seed,), seed=args.seed)
    task.set_modes(args.mode)
    checkpoint = torch.load(args.checkpoint, weights_only=False)
    policy = SourceTaskPolicy.from_checkpoint(checkpoint, task=task, device="cpu",
                                              memory_factory=base.memory_factory())
    public, actions = [task.observe()], []
    while task.state.status[0] == 0:
        action = policy.act(portable_history(task))[0]
        result = task.step(action)
        actions.append(action.copy())
        public.append(result.observation)

    output = Path(args.output)
    episode_dir = output.with_suffix("")
    if episode_dir.exists():
        raise SystemExit(f"episode directory already exists: {episode_dir}")
    _, report = save_source_episode(episode_dir, task, public, actions, mode=args.mode, role="gif_rollout")
    outcomes = report["evaluation"]["outcomes"]
    print(f"{args.task} {args.robot} {args.mechanism} mode {args.mode} seed {args.seed}: {outcomes}, "
          f"{len(actions)} controls", flush=True)

    records = json.loads((episode_dir / "episode_records.json").read_text())
    package = Path(episode_module.__file__).resolve().parent
    payload = episode_module._evidence_encode({
        "schema_version": episode_module.EVIDENCE_VERSION,
        "contract_version": task.spec.describe()["contract_version"],
        "task_spec": asdict(task.spec),
        "evaluation": report["evaluation"],
        "evaluator_sources": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in episode_module._evaluator_source_names(task.spec)
        },
        "records": records,
        "scope": "local FADA run, re-wrapped for visualization only",
    })
    evidence = episode_dir / "evidence.json.gz"
    evidence.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))
    outcome = ", ".join(f"{key} {value}" for key, value in outcomes.items())
    subtitle = f"{args.robot} | {args.mechanism} | mode {args.mode} | {outcome}"
    render_episode_evidence(evidence, output, maximum_frames=args.frames, fps=12, width=560, height=420,
                            title=args.title or output.stem, subtitle=subtitle)
    print("wrote", output, flush=True)


if __name__ == "__main__":
    main()
