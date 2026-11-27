"""Visual logs for the local FADA T1 run: GIF replays and TCP path plots.

GIFs reuse the repository renderer (genedynamics.tasks.transfer.visualization),
which restores recorded joint states and never advances physics. Saved
episodes are wrapped into the renderer's evidence schema first.

Usage:
  python experiments/fada_t1/visualize.py --run v0 gif  <episode_dir> [--robot panda] [--title T]
  python experiments/fada_t1/visualize.py --run v0 paths
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from genedynamics.envs.adapters.transfer_task import instantiate_task
from genedynamics.tasks.transfer import episode as episode_module
from genedynamics.tasks.transfer import visualization as visualization_module
from genedynamics.tasks.transfer.visualization import render_episode_evidence

REPO = Path(__file__).resolve().parents[2]
MENAGERIE_PANDA = REPO / "third_party/mujoco_menagerie/franka_emika_panda/panda_nohand.xml"


def _panda_visual_donor():
    """The repo Panda MJCF has primitive collision geoms only; borrow menagerie meshes.

    Body names match (link0..link7), so only visual geoms are added; the replay
    scene, kinematics and collision proxies still come from the task workcell.
    """
    import genedynamics.robots.panda.profile as panda_module
    original_profile = panda_module.panda_profile
    original_presentation = visualization_module._presentation_model

    class _Donor:
        def model_path(self):
            return str(MENAGERIE_PANDA)

    def presentation(scene, spec, states, **kwargs):
        if spec.config.robot != "panda":
            return original_presentation(scene, spec, states, **kwargs)
        panda_module.panda_profile = lambda: _Donor()
        try:
            return original_presentation(scene, spec, states, **kwargs)
        finally:
            panda_module.panda_profile = original_profile

    visualization_module._presentation_model = presentation


_panda_visual_donor()


def write_evidence(episode_dir: Path, robot: str) -> Path:
    """Wrap episode_records.json + report.json into the renderer's evidence file."""
    records = json.loads((episode_dir / "episode_records.json").read_text())
    report = json.loads((episode_dir / "report.json").read_text())
    spec = instantiate_task("T1", robot=robot, history_len=30).spec
    package = Path(episode_module.__file__).resolve().parent
    payload = episode_module._evidence_encode({
        "schema_version": episode_module.EVIDENCE_VERSION,
        "contract_version": spec.describe()["contract_version"],
        "task_spec": asdict(spec),
        "evaluation": report["evaluation"],
        "evaluator_sources": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in episode_module._evaluator_source_names(spec)
        },
        "records": records,
        "scope": "local FADA T1 run, re-wrapped for visualization only",
    })
    path = episode_dir / "evidence.json.gz"
    path.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))
    return path


def make_gif(episode_dir: Path, robot: str, title: str | None, output: Path):
    evidence = write_evidence(episode_dir, robot)
    report = json.loads((episode_dir / "report.json").read_text())
    subtitle = f"{robot} | mode {report['requested_mode']} | {report['evaluation']['outcomes']}"
    output.parent.mkdir(parents=True, exist_ok=True)
    render_episode_evidence(evidence, output, maximum_frames=100, fps=12, width=560, height=420,
                            title=title or episode_dir.name, subtitle=subtitle)
    print("wrote", output)


def plot_paths(root: Path, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [("teacher (demo)", sorted(glob.glob(str(root / "teacher/train/*/episode.npz")))[::4], "tab:green")]
    for r in sorted(glob.glob(str(root / "dagger/round*"))):
        name = Path(r).name
        groups.append((f"DAgger {name}", sorted(glob.glob(f"{r}/episodes/*/primary/episode.npz")), None))
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, max(1, len(groups) - 1)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    goal = None
    for index, (label, files, color) in enumerate(groups):
        color = color or colors[index - 1]
        for k, f in enumerate(files):
            data = np.load(f)
            p = data["public.tcp_position"]
            goal = data["public.goal_position"][0]
            kw = dict(color=color, alpha=0.8, lw=1.4, label=label if k == 0 else None)
            axes[0].plot(p[:, 0], p[:, 1], **kw)
            axes[1].plot(p[:, 0], p[:, 2], **kw)
            axes[0].plot(p[-1, 0], p[-1, 1], "x", color=color)
            axes[1].plot(p[-1, 0], p[-1, 2], "x", color=color)
    for ax, (i, j, name) in zip(axes, ((0, 1, "top view (x-y)"), (0, 2, "side view (x-z)"))):
        if goal is not None:
            ax.plot(goal[i], goal[j], "r*", ms=16, label="goal")
        ax.set_title(name)
        ax.set_xlabel("x [m]")
        ax.set_ylabel(("y" if j == 1 else "z") + " [m]")
        ax.grid(alpha=0.3)
        ax.set_aspect("equal", adjustable="datalim")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("T1 Panda source: TCP paths (x = episode end)")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    print("wrote", output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="v0")
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gif")
    g.add_argument("episode_dir")
    g.add_argument("--robot", default="panda")
    g.add_argument("--title")
    g.add_argument("--output")
    sub.add_parser("paths")
    args = parser.parse_args()
    root = Path("results/_local/fada_t1") / args.run
    media = root / "media"
    if args.cmd == "gif":
        episode_dir = Path(args.episode_dir)
        output = Path(args.output) if args.output else media / f"{episode_dir.parent.name}_{episode_dir.name}.gif"
        make_gif(episode_dir, args.robot, args.title, output)
    else:
        plot_paths(root, media / "source_paths.png")


if __name__ == "__main__":
    main()
