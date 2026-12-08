"""Margin probe for saved PPO curriculum checkpoints: where does the deterministic policy settle?

The curriculum gate ends an episode as soon as the TCP is within 12 mm of the first waypoint, so
the dev success rate only says on which side of 12 mm the policy happens to land. This probe
disables that gate (episodes run until the environment ends them or `--max-controls`) and
records, per checkpoint and dev seed, the full distance trace of the deterministic actor mean:
  * gate_step : first control with distance < 12 mm (what the gated dev evaluation would see)
  * min_mm    : closest distance over the whole episode
  * settle_mm : mean distance over the last `--settle-window` controls (steady-state error)
No training, no optimizer step, no new checkpoint.

Usage (from the repository root):
  JAX_PLATFORMS=cpu python experiments/fada_native/ppo_margin_probe.py \
      --run-dir /path/to/ppo_9cm_reset_control_20261206 --models 0 1 2 ... 13
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--interface-dir", default=None)
    parser.add_argument("--fraction", type=float, default=0.75)
    parser.add_argument("--models", type=int, nargs="+", default=list(range(14)))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--mode", type=int, default=0)
    parser.add_argument("--dev-seed-base", type=int, default=194800000)
    parser.add_argument("--max-controls", type=int, default=300)
    parser.add_argument("--settle-window", type=int, default=50)
    parser.add_argument("--output", default="results/_local/fada_native/ppo_margin_probe")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--shift", nargs="*", default=[],
                        help="offset interventions BASE:FROM:TO:SIGN, e.g. 0:0:1:+ adds to model_BASE the "
                             "state-independent part of the action-mean change model_FROM -> model_TO, "
                             "averaged over the states of the saved PPO batches (SIGN + or -)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    run_dir = Path(args.run_dir).resolve()
    stage = run_dir / f"stage_{args.fraction}"
    interface_dir = Path(args.interface_dir) if args.interface_dir else run_dir.parent / "ppo_goal_scale_20261206"
    sys.path.insert(0, str(interface_dir))
    sys.path.insert(0, str(run_dir))
    import ppo_teacher as P
    import curriculum
    curriculum.install()
    gate_m = curriculum.THRESHOLD
    curriculum.THRESHOLD = -1.0  # disable the success gate; environment terminations still apply

    def load(k):
        saved = torch.load(stage / f"model_{k}.pt", map_location="cpu", weights_only=False)
        cfg = P.PPOConfig(**saved["config"])
        model = P.ActorCritic(saved["obs_dim"], len(saved["model"]["std"]), cfg.hidden)
        model.load_state_dict(saved["model"])
        model.eval()
        return model, cfg

    def make(seed, cfg):
        # Same construction as the run's make(): mode-0 first waypoint moved to `fraction`.
        task = P.make_task(seed, cfg.source_dynamics, box_collision_mode=cfg.box_collision_mode)
        task.reset((seed,), seed=seed)
        task.set_modes(args.mode)
        it = P.OracleInterface(task, args.mode)
        if args.mode == 0:
            pos = task.observe()["tcp_position"][0].copy()
            it.route[0] = pos + args.fraction * (it.route[0] - pos)
        return task, it, it.features(task.observe())

    def episode(model, cfg, seed):
        task, it, x = make(seed, cfg)
        trace, means, env_done = [], [], False
        while not env_done and len(trace) < args.max_controls:
            with torch.no_grad():
                mean = model.actor(torch.from_numpy(x)[None])[0]
            x, _, env_done, _, info = curriculum.step(task, it, mean.numpy(), cfg)
            trace.append(info["after"] * 1000.0)
            means.append(mean.numpy().astype(np.float64))
        trace = np.asarray(trace)
        below = np.flatnonzero(trace < gate_m * 1000.0)
        return dict(seed=seed, controls=len(trace), env_done=bool(env_done),
                    gate_step=int(below[0]) + 1 if below.size else None,
                    min_mm=float(trace.min()), min_step=int(trace.argmin()) + 1,
                    settle_mm=float(trace[-args.settle_window:].mean()),
                    settle_action_norm=float(np.linalg.norm(np.mean(means[-args.settle_window:], axis=0))),
                    trace_mm=[round(v, 3) for v in trace.tolist()])

    seeds = [args.dev_seed_base + 2 * i + args.mode for i in range(args.episodes)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(run_dir=str(run_dir), fraction=args.fraction, seeds=seeds, gate_mm=gate_m * 1000.0,
                  max_controls=args.max_controls, settle_window=args.settle_window, training=False, models={})
    variants = [(str(k), k, None) for k in args.models]
    if args.shift:
        batches = sorted(stage.glob("batch_*.pt"))
        states = torch.cat([torch.load(b, map_location="cpu", weights_only=False)["batch"][0] for b in batches])
        report["shift_states"] = int(len(states))
        variants = [] if args.models == parser.get_default("models") else variants
        for item in args.shift:
            base, src, dst, sign = item.split(":")
            with torch.no_grad():
                offset = (load(int(dst))[0].actor(states) - load(int(src))[0].actor(states)).mean(0)
            variants.append((f"{base}{sign}d({src}->{dst})", int(base), (1.0 if sign == "+" else -1.0) * offset))
    started = time.monotonic()
    for name, k, offset in variants:
        model, cfg = load(k)
        if offset is not None:
            # The actor ends in a linear layer, so adding to its bias shifts the mean by exactly `offset`.
            with torch.no_grad():
                model.actor[-1].bias += offset
        rows = [episode(model, cfg, s) for s in seeds]
        settle = np.array([r["settle_mm"] for r in rows])
        mins = np.array([r["min_mm"] for r in rows])
        gated = sum(r["gate_step"] is not None for r in rows)
        report["models"][name] = dict(offset=None if offset is None else [round(v, 5) for v in offset.tolist()], gate_passes=gated, settle_mm_median=float(np.median(settle)),
                                        settle_mm_iqr=[float(np.percentile(settle, 25)), float(np.percentile(settle, 75))],
                                        min_mm_median=float(np.median(mins)), rows=rows)
        print(f"{name:>14}: gate {gated:2d}/{len(rows)} | min median {np.median(mins):6.2f} mm | "
              f"settle median {np.median(settle):6.2f} mm (IQR {np.percentile(settle, 25):.2f}-{np.percentile(settle, 75):.2f}) | "
              f"{time.monotonic() - started:.0f}s", flush=True)
    target = out / ("report_shift.json" if args.shift else "report.json")
    target.write_text(json.dumps(report) + "\n")
    print(f"wrote {target}", flush=True)


if __name__ == "__main__":
    main()
