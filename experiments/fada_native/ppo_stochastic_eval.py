"""Deterministic versus sampled evaluation of saved PPO curriculum checkpoints (no training).

Question: when the deterministic actor mean regresses on the 9 cm first waypoint, does the
sampled policy that PPO actually optimizes regress too?

For every checkpoint and every dev seed the script runs
  * the deterministic actor mean (the existing dev evaluation), and
  * `--repeats` episodes sampled from the checkpoint's own Gaussian (the training distribution),
with the same per-(seed, repeat) noise stream for every checkpoint, so checkpoints are paired.

The deterministic pass must reproduce the stored dev records of the source run seed by seed
(`--reference`); otherwise the script stops before any sampled episode.

Decision rule, fixed before running (fractions over all episodes of a checkpoint):
  supported : sampled success >= 0.9 for every checkpoint, while the deterministic success of
              the last checkpoint is at most 0.2
  rejected  : sampled success of the last checkpoint is at most its deterministic success + 0.15
  otherwise : inconclusive
No training, no optimizer step, no new checkpoint.

Usage (from the repository root):
  JAX_PLATFORMS=cpu python experiments/fada_native/ppo_stochastic_eval.py \
      --run-dir /path/to/ppo_9cm_reset_control_20261206 --models 0 4 8 13
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="curriculum run with stage_<fraction>/model_<k>.pt")
    parser.add_argument("--interface-dir", default=None,
                        help="folder holding the diagnostic interface.py (default: sibling ppo_goal_scale_20261206)")
    parser.add_argument("--fraction", type=float, default=0.75)
    parser.add_argument("--models", type=int, nargs="+", default=[0, 4, 8, 13])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3, help="sampled episodes per dev seed")
    parser.add_argument("--mode", type=int, default=0)
    parser.add_argument("--dev-seed-base", type=int, default=194800000)
    parser.add_argument("--max-controls", type=int, default=500)
    parser.add_argument("--reference", nargs="*", default=None,
                        help="stored deterministic dev records as model:path (default: model 13 -> dev_13.json)")
    parser.add_argument("--output", default="results/_local/fada_native/ppo_stochastic_eval")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    run_dir = Path(args.run_dir).resolve()
    stage = run_dir / f"stage_{args.fraction}"
    interface_dir = Path(args.interface_dir) if args.interface_dir else run_dir.parent / "ppo_goal_scale_20261206"
    sys.path.insert(0, str(interface_dir))
    sys.path.insert(0, str(run_dir))
    import ppo_teacher as P
    from curriculum import install, step  # the run's own episode step, reward and 12 mm terminal rule
    install()

    def load(k):
        saved = torch.load(stage / f"model_{k}.pt", map_location="cpu", weights_only=False)
        cfg = P.PPOConfig(**saved["config"])
        model = P.ActorCritic(saved["obs_dim"], len(saved["model"]["std"]), cfg.hidden)
        model.load_state_dict(saved["model"])
        model.eval()
        return model, cfg, P.sha256(stage / f"model_{k}.pt")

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

    def episode(model, cfg, seed, noise_seed=None):
        task, it, x = make(seed, cfg)
        generator = None if noise_seed is None else torch.Generator().manual_seed(noise_seed)
        controls, closest, success, done = 0, float("inf"), False, False
        while not done and controls < args.max_controls:
            with torch.no_grad():
                inp = torch.from_numpy(x)[None]
                mean = model.actor(inp)[0]
                if generator is None:
                    raw = mean
                else:
                    std = model.distribution(inp).stddev[0]
                    raw = mean + std * torch.randn(mean.shape, generator=generator)
            x, _, done, success, info = step(task, it, raw.numpy(), cfg)
            controls += 1
            closest = min(closest, info["after"])
        outcome = "stage_success" if success else (next(iter(task.evaluate()["outcomes"])) if done else "cap")
        return dict(seed=seed, noise_seed=noise_seed, success=bool(success), controls=controls,
                    closest_mm=closest * 1000.0, outcome=outcome)

    references = {}
    for item in (args.reference if args.reference is not None else [f"13:{stage / 'dev_13.json'}"]):
        k, path = item.split(":", 1)
        rows = [r for r in json.loads(Path(path).read_text()) if abs(r["fraction"] - args.fraction) < 1e-9]
        references[int(k)] = {r["seed"]: r for r in rows}

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [args.dev_seed_base + 2 * i + args.mode for i in range(args.episodes)]
    rule = dict(supported="sampled >= 0.9 for every checkpoint and deterministic(last) <= 0.2",
                rejected="sampled(last) <= deterministic(last) + 0.15", otherwise="inconclusive")
    report = dict(run_dir=str(run_dir), fraction=args.fraction, mode=args.mode, seeds=seeds, repeats=args.repeats,
                  threshold_mm=12.0, decision_rule=rule, training=False, models={})
    controls_total = 0
    started = time.monotonic()
    for k in args.models:
        model, cfg, digest = load(k)
        det = [episode(model, cfg, s) for s in seeds]
        controls_total += sum(r["controls"] for r in det)
        if k in references:
            ref = references[k]
            mismatched = [r["seed"] for r in det if r["seed"] in ref and (
                r["success"] != ref[r["seed"]]["success"] or r["controls"] != ref[r["seed"]]["controls"]
                or abs(r["closest_mm"] - ref[r["seed"]]["closest_mm"]) > 1e-6)]
            if mismatched or len(ref) != len(seeds):
                raise SystemExit(f"model_{k}: deterministic pass does not reproduce the stored dev records "
                                 f"(seeds {mismatched[:5]}); stopping before sampled episodes")
            print(f"model_{k}: deterministic pass reproduces the stored dev records on all {len(seeds)} seeds", flush=True)
        sampled = [episode(model, cfg, s, noise_seed=1_000_003 * rep + s) for s in seeds for rep in range(args.repeats)]
        controls_total += sum(r["controls"] for r in sampled)

        def summary(rows):
            return dict(successes=sum(r["success"] for r in rows), episodes=len(rows),
                        rate=sum(r["success"] for r in rows) / len(rows),
                        closest_mm_mean=float(np.mean([r["closest_mm"] for r in rows])),
                        closest_mm_median=float(np.median([r["closest_mm"] for r in rows])),
                        outcomes={o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})})
        std = model.std.detach().clamp_min(1e-6).tolist()
        report["models"][str(k)] = dict(sha256=digest, std=[round(v, 4) for v in std],
                                        deterministic=summary(det), sampled=summary(sampled),
                                        deterministic_rows=det, sampled_rows=sampled)
        d, s = report["models"][str(k)]["deterministic"], report["models"][str(k)]["sampled"]
        print(f"model_{k}: deterministic {d['successes']}/{d['episodes']} (closest {d['closest_mm_mean']:.2f} mm) | "
              f"sampled {s['successes']}/{s['episodes']} (closest {s['closest_mm_mean']:.2f} mm) | "
              f"{time.monotonic() - started:.0f}s", flush=True)

    last = report["models"][str(args.models[-1])]
    sampled_rates = [m["sampled"]["rate"] for m in report["models"].values()]
    if min(sampled_rates) >= 0.9 and last["deterministic"]["rate"] <= 0.2:
        verdict = "supported"
    elif last["sampled"]["rate"] <= last["deterministic"]["rate"] + 0.15:
        verdict = "rejected"
    else:
        verdict = "inconclusive"
    report.update(verdict=verdict, controls=controls_total, seconds=round(time.monotonic() - started, 1))
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"verdict: {verdict} | {controls_total} evaluation controls | wrote {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
