"""Braking variant of the 9 cm first-waypoint PPO curriculum (diagnostic, source Panda T1 mode 0).

Finding that motivates it (ppo_margin_probe.py): the parent policy sweeps past the first
waypoint at a constant ~1.2 mm/control and never slows down. Stage success only requires the
sweep to pass within 12 mm, the closest approach is ~10 mm, and every PPO update adds a
near-constant action offset that moves the sweep by ~3 mm, so dev success flips between 0/20
and 20/20 from one update to the next.

Single change against ppo_9cm_reset_control_20261206/run.py: the stage success condition.
  old: distance < 12 mm
  new: distance < 12 mm AND TCP displacement in that control < --v-max-mm (default 0.3 mm,
       a quarter of the parent's cruise speed)
Everything else is kept: parent checkpoint, Adam state and RNG, reward coefficients (the
progress term 20*(before-after) telescopes, so a sweep that passes and leaves now pays for
leaving), 16 environments (12 retention slots on 3/4.5/6/9 cm, 4 current slots on 9 cm),
24 steps per update, 1 PPO epoch, adaptive KL, training seeds, dev seeds. The episode no longer
ends at the first crossing, so the waypoint is held at 0 (the interface would otherwise switch
the target feature to waypoint 1 at 12 mm).

Rule "speed" (v1) result: 0 braked successes in training; with no success ever sampled, the
telescoping progress term made "move less" better than "pass and leave", and the policy drifted
away from the target (9 cm closest 10 mm -> 62 mm after 200 updates, 76,800 training controls;
verdict failed, results/_local/fada_native/ppo_brake/summary.json).

Rule "dwell" (v2), the alternative selectable with --success-rule dwell:
  per-control reward +--dwell-reward (default 0.5) while distance < 12 mm, and stage success
  once the TCP has stayed within 12 mm for --dwell-steps consecutive controls (default 25,
  0.5 s). A sweep through the center at the parent's speed stays inside ~20 controls, so
  success needs slowing down, while the current sweep (~11 controls inside) already earns part
  of the dwell reward, giving a dense signal toward staying. 0.5 rather than 0.1: at 0.1 a sweep
earns ~1.1 but pays ~3 in progress for leaving, so "do not move" would again beat "approach";
at 0.5 the sweep nets positive and every extra control inside adds 0.5.
Result (200 updates): verdict failed on 9 cm (0/20, closest 18 mm), but 3 cm dwell success 20/20
in 71 controls. With no success, all 16 episodes time out together at 500 controls, so only ~4 of
every ~21 updates contain approach data (results/_local/fada_native/ppo_brake_dwell/).

Training cadence (v3), --episode-cap N: a training episode that reaches N controls without
success ends as a timeout (terminal, legacy_v1 failure -5, the same handling as the 500-control
environment timeout), and the first episode of slot s is capped at N - s*N/16 so the 16 slots
reset at staggered times. Every batch then holds approach and dwell controls. Evaluation keeps
the 500-control environment cap. Default 0 keeps the v1/v2 behaviour (no extra cap).
Result with --episode-cap 150 (200 updates): verdict failed. 9 cm closest 2.97 mm at update 25,
then the deterministic policy stopped moving (closest equals the start distance on every level
at update 200); 3 dwell successes in training over all levels
(results/_local/fada_native/ppo_brake_dwell_cap150/).

Critic warmup (v4), --critic-warmup N: the parent critic was fit to the old reward (episode ends
with +10 at the first 12 mm crossing), so under the new rule it overvalues states near the
target and gives approaching actions negative advantages. For the first N updates the actor is
frozen (data from the parent policy) and only the critic is trained, with --warmup-epochs passes
over each batch; then the usual actor-critic updates run for --updates more updates.
Result with --episode-cap 150 --critic-warmup 50 (value loss 4.82 -> 0.57): verdict failed.
Final dwell success 3 cm 20/20, 4.5 cm 20/20, 6 cm 3/20, 9 cm 0/20 (closest 27 mm)
(results/_local/fada_native/ppo_brake_dwell_cap150_warm50/). Probe of the parent actor: flipping
the target-error input leaves the commanded velocity direction unchanged (median cosine 0.97);
the first waypoint lies almost straight above the start for these seeds, so the policy can move
along a memorized direction without reading the error.

Decision rule, fixed before running, on the final checkpoint, deterministic mean, dev seeds:
  learned  : 9 cm braked success >= 18/20, AND 9 cm braked success with the parent's update-1
             action offset added (the perturbation that took the parent from 20/20 to 0/20)
             >= 15/20, AND braked success >= 16/20 on each retention level
  failed   : 9 cm braked success < 10/20
  otherwise: partial
Intermediate evaluations (9 cm only) are reported as a curve; they never stop training or
select a checkpoint.

Usage (from the repository root):
  JAX_PLATFORMS=cpu python experiments/fada_native/ppo_brake_reward.py --diagnostic-root /path/to/historical/outputs --updates 200
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PARENT_OFFSET = Path("results/_local/fada_native/ppo_margin_probe/report_shift.json")
THRESHOLD_M = 0.012
LEVELS = [0.25, 0.375, 0.5, 0.75]
CURRENT = 0.75
DEV_SEED_BASE = 194800000
TRAIN_SEED_BASE = 196000000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--diagnostic-root", type=Path, required=True,
                        help="external historical artifacts root containing ppo_goal_scale_20261206/interface.py")
    parser.add_argument("--parent-checkpoint", type=Path,
                        help="existing recovery state; defaults to the historical path under diagnostic-root")
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--success-rule", choices=["speed", "dwell"], default="speed")
    parser.add_argument("--dwell-steps", type=int, default=25)
    parser.add_argument("--dwell-reward", type=float, default=0.5)
    parser.add_argument("--critic-warmup", type=int, default=0, help="critic-only updates before PPO updates")
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--episode-cap", type=int, default=0, help="training episode cap in controls (0: none)")
    parser.add_argument("--v-max-mm", type=float, default=0.3, help="max TCP displacement per control at success")
    parser.add_argument("--max-controls", type=int, default=500, help="evaluation episode cap (environment timeout)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--output", default="results/_local/fada_native/ppo_brake")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    OUTPUTS = args.diagnostic_root.resolve()
    PARENT = args.parent_checkpoint or OUTPUTS / "ppo_9cm_stability_20261206/epochs1/stage_0.75/state_13.pt"
    if not (OUTPUTS / "ppo_goal_scale_20261206/interface.py").is_file() or not PARENT.is_file():
        parser.error("historical diagnostic helper and parent recovery checkpoint must be supplied separately")
    torch.set_num_threads(args.threads)

    sys.path.insert(0, str(OUTPUTS / "ppo_goal_scale_20261206"))
    import ppo_teacher as P
    import ppo_resume as R
    from interface import SCALE_M, install
    from genedynamics.core.control.transfer import orientation_distance
    install()

    out = Path(args.output)
    if (out / "status.json").exists():
        raise SystemExit(f"{out} already holds a run; choose another --output")
    out.mkdir(parents=True, exist_ok=True)
    v_max = args.v_max_mm / 1000.0

    recovery = torch.load(PARENT, weights_only=False, map_location="cpu")
    saved = recovery["checkpoint"]
    cfg = P.PPOConfig(**saved["config"])
    assert cfg.epochs == 1 and cfg.reward_version == "legacy_v1"
    model = P.ActorCritic(saved["obs_dim"], len(saved["model"]["std"]), cfg.hidden)
    model.load_state_dict(saved["model"])
    opts = [torch.optim.AdamW(list(model.actor.parameters()) + [model.std], lr=cfg.lr, weight_decay=cfg.weight_decay),
            torch.optim.AdamW(model.critic.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)]
    for opt, state in zip(opts, saved["optimizer"]):
        opt.load_state_dict(copy.deepcopy(state))
    R.restore_rng(recovery["rng"])

    def make(seed, fraction):
        task = P.make_task(seed, cfg.source_dynamics, box_collision_mode=cfg.box_collision_mode)
        task.reset((seed,), seed=seed)
        task.set_modes(0)
        it = P.OracleInterface(task, 0)
        it.dwell = 0  # consecutive controls within 12 mm
        pos = task.observe()["tcp_position"][0].copy()
        it.route[0] = pos + fraction * (it.route[0] - pos)
        return task, it, it.features(task.observe())

    def hold_waypoint(it, x, obs):
        # The interface advances to waypoint 1 once within 12 mm; this stage targets waypoint 0 only.
        if it.waypoint != 0:
            it.waypoint = 0
            x = x.copy()
            x[-12:-9] = (it.route[0] - obs["tcp_position"][0]) / SCALE_M
            x[-9:-5] = np.eye(4)[0]
        return x

    def step(task, it, raw):
        target = it.route[0]
        p0 = task.observe()["tcp_position"][0].copy()
        before = float(np.linalg.norm(p0 - target))
        result = task.step(it.decode(raw))
        p1 = result.observation["tcp_position"][0]
        after = float(np.linalg.norm(p1 - target))
        speed = float(np.linalg.norm(p1 - p0))
        env_done = bool(result.done[0])
        inside = after < THRESHOLD_M
        it.dwell = it.dwell + 1 if inside else 0
        if args.success_rule == "speed":
            success = bool(inside and speed < v_max and not env_done)
        else:
            success = bool(it.dwell >= args.dwell_steps and not env_done)
        done = success or env_done
        x = hold_waypoint(it, it.features(result.observation), result.observation)
        angle = float(orientation_distance(np, result.observation["tcp_rotation"][0],
                                           result.observation["goal_rotation"][0]))
        terms = P.reward_terms(cfg.reward_version, before, after, angle, success, success, done, raw)
        if args.success_rule == "dwell":
            terms["dwell"] = args.dwell_reward * float(inside)
        return x, sum(terms.values()), done, success, dict(after=after, speed=speed, env_done=env_done)

    controls = dict(training=0, evaluation=0)

    def evaluate(net, levels, offset=None, sampled_repeats=0):
        rows = []
        rng = R.rng_state("cpu")
        for frac in levels:
            for i in range(args.episodes):
                seed = DEV_SEED_BASE + 2 * i
                for rep in range(max(1, sampled_repeats)):
                    gen = torch.Generator().manual_seed(1_000_003 * rep + seed) if sampled_repeats else None
                    task, it, x = make(seed, frac)
                    n, closest, crossed, success, speeds = 0, float("inf"), False, False, []
                    done = False
                    while not done and n < args.max_controls:
                        with torch.no_grad():
                            inp = torch.from_numpy(x)[None]
                            mean = net.actor(inp)[0]
                            if offset is not None:
                                mean = mean + offset
                            raw = mean if gen is None else mean + net.distribution(inp).stddev[0] * torch.randn(mean.shape, generator=gen)
                        x, _, done, success, info = step(task, it, raw.numpy())
                        n += 1
                        closest = min(closest, info["after"])
                        crossed = crossed or info["after"] < THRESHOLD_M
                        speeds.append(info["speed"])
                    controls["evaluation"] += n
                    rows.append(dict(seed=seed, fraction=frac, repeat=rep, success=success, crossed_12mm=crossed,
                                     controls=n, closest_mm=closest * 1000, final_speed_mm=speeds[-1] * 1000,
                                     outcome="braked_success" if success else (
                                         next(iter(task.evaluate()["outcomes"])) if done else "cap")))
        R.restore_rng(rng)
        groups = {}
        for frac in levels:
            sel = [r for r in rows if r["fraction"] == frac]
            groups[str(frac)] = dict(successes=sum(r["success"] for r in sel), crossed=sum(r["crossed_12mm"] for r in sel),
                                     episodes=len(sel), closest_mm_median=float(np.median([r["closest_mm"] for r in sel])),
                                     controls_median=float(np.median([r["controls"] for r in sel])))
        return groups, rows

    def save(tag):
        ck = dict(saved, model=model.state_dict(), optimizer=[o.state_dict() for o in opts],
                  iteration=saved["iteration"] + update_count, success_rule=args.success_rule, brake_v_max_mm=args.v_max_mm,
                  dwell_steps=args.dwell_steps, dwell_reward=args.dwell_reward, qualified=False,
                  full_task_qualified=False, diagnostic_only=True)
        R.atomic_torch(out / f"model_{tag}.pt", ck)

    plan = dict(parent=str(PARENT), parent_sha256=P.sha256(PARENT), changed_variable=("stage success needs speed < v_max" if args.success_rule == "speed" else
                                  "stage success needs dwell_steps inside 12 mm, plus dwell reward per control inside"),
                success_rule=args.success_rule, dwell_steps=args.dwell_steps, dwell_reward=args.dwell_reward,
                v_max_mm=args.v_max_mm, threshold_mm=THRESHOLD_M * 1000, updates=args.updates, eval_every=args.eval_every,
                num_envs=16, current_slots=4, retention_slots=12, steps_per_update=24, levels=LEVELS,
                training_seed_base=TRAIN_SEED_BASE, dev_seed_base=DEV_SEED_BASE, config=saved["config"],
                decision_rule=dict(learned="9cm >= 18/20 and 9cm with parent update-1 offset >= 15/20 and each retention level >= 16/20",
                                   failed="9cm < 10/20", otherwise="partial"),
                critic_warmup=args.critic_warmup, warmup_epochs=args.warmup_epochs, episode_cap=args.episode_cap, staggered_first_episodes=bool(args.episode_cap),
                aws_started=False, new_reward_condition=True)
    R.atomic_json(out / "plan.json", plan)

    # Training environments: slots 12..15 on the current level, slots 0..11 rotate all levels.
    resets = [0] * 16

    def reset(slot):
        frac = CURRENT if slot >= 12 else LEVELS[(slot + resets[slot]) % len(LEVELS)]
        return (*make(TRAIN_SEED_BASE + slot + resets[slot] * 1000, frac), frac)

    def cap_for(slot):
        if not args.episode_cap:
            return None
        # First episode of each slot is shortened so the 16 slots reset at staggered times.
        return max(1, args.episode_cap - slot * args.episode_cap // 16) if resets[slot] == 0 else args.episode_cap

    envs = [reset(slot) for slot in range(16)]
    ages = [0] * 16
    counts = {str(f): dict(episodes=0, successes=0, controls=0) for f in LEVELS}
    metrics, curve = [], []
    update_count = 0
    started = time.monotonic()
    groups, _ = evaluate(model, [CURRENT])
    curve.append(dict(update=0, **groups[str(CURRENT)]))
    print(f"update   0 | 9cm braked {groups['0.75']['successes']}/{args.episodes} crossed {groups['0.75']['crossed']}/{args.episodes} "
          f"closest {groups['0.75']['closest_mm_median']:.2f} mm", flush=True)
    save(0)
    def critic_update(batch):
        # Same value loss and clipping as P.update, critic optimizer only; the actor is untouched.
        x, _, _, _, _, old_value, returns, _ = batch
        losses = []
        for _ in range(args.warmup_epochs):
            for ids in torch.tensor_split(torch.randperm(len(x)), cfg.minibatches):
                value = model.critic(x[ids]).squeeze(-1)
                clipped = old_value[ids] + (value - old_value[ids]).clamp(-cfg.clip, cfg.clip)
                loss = torch.maximum((value - returns[ids]).square(), (clipped - returns[ids]).square()).mean()
                opts[1].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.critic.parameters(), cfg.grad_clip)
                opts[1].step()
                losses.append(float(loss.detach()))
        return dict(actor_loss=0.0, critic_loss=float(np.mean(losses[:cfg.minibatches])),
                    critic_loss_last=float(np.mean(losses[-cfg.minibatches:])), kl=0.0, phase="critic_warmup")

    actor_before = copy.deepcopy(model.actor.state_dict())
    total_updates = args.critic_warmup + args.updates
    for update in range(1, total_updates + 1):
        R.atomic_json(out / "status.json", dict(state="training", update=update, controls=controls))
        storage = [[] for _ in range(8)]
        for _ in range(24):
            x = torch.from_numpy(np.stack([e[2] for e in envs]))
            with torch.no_grad():
                dist = model.distribution(x)
                raw = dist.sample()
                value = model.critic(x).squeeze(-1)
                logp = dist.log_prob(raw).sum(-1)
            rewards, dones = [], []
            for slot, (task, it, _, frac) in enumerate(envs):
                feats, reward, done, success, _ = step(task, it, raw[slot].numpy())
                ages[slot] += 1
                cap = cap_for(slot)
                if not done and cap is not None and ages[slot] >= cap:
                    done = True
                    reward -= 5.0  # legacy_v1 failure term, as for the environment timeout
                controls["training"] += 1
                counts[str(frac)]["controls"] += 1
                rewards.append(reward)
                dones.append(done)
                if done:
                    counts[str(frac)]["episodes"] += 1
                    counts[str(frac)]["successes"] += int(success)
                    resets[slot] += 1
                    ages[slot] = 0
                    envs[slot] = reset(slot)
                else:
                    envs[slot] = (task, it, feats, frac)
            for buf, v in zip(storage, (x, raw, logp, dist.mean, dist.stddev, value,
                                        torch.tensor(rewards), torch.tensor(dones, dtype=torch.float32))):
                buf.append(v.detach())
        with torch.no_grad():
            last = model.critic(torch.from_numpy(np.stack([e[2] for e in envs]))).squeeze(-1)
        adv, ret = P.gae(torch.stack(storage[6]), torch.stack(storage[5]), torch.stack(storage[7]), last, cfg.gamma, cfg.lam)
        batch = tuple(torch.stack(v).flatten(0, 1) for v in storage[:6]) + (ret.flatten(), adv.flatten())
        if update <= args.critic_warmup:
            row = critic_update(batch)
            if update == args.critic_warmup:
                assert all(torch.equal(v, actor_before[k]) for k, v in model.actor.state_dict().items())
                print(f"critic warmup done: {update} updates, value loss first minibatches {(metrics[0] if metrics else row)['critic_loss']:.3f} "
                      f"-> last {row['critic_loss_last']:.3f} | {controls['training']} train controls", flush=True)
        else:
            row = P.update(model, opts, batch, cfg)
        update_count += 1
        row.update(update=update, training_controls=controls["training"], mean_reward=float(torch.stack(storage[6]).mean()),
                   actor_lr=opts[0].param_groups[0]["lr"], mean_std=float(model.std.detach().mean()),
                   counts=copy.deepcopy(counts))
        metrics.append(row)
        R.atomic_json(out / "metrics.json", metrics)
        if update > args.critic_warmup and ((update - args.critic_warmup) % args.eval_every == 0 or update == total_updates):
            groups, _ = evaluate(model, [CURRENT])
            curve.append(dict(update=update, **groups[str(CURRENT)]))
            R.atomic_json(out / "curve.json", curve)
            save(update)
            c = counts[str(CURRENT)]
            print(f"update {update:3d} | 9cm braked {groups['0.75']['successes']}/{args.episodes} crossed {groups['0.75']['crossed']}/{args.episodes} "
                  f"closest {groups['0.75']['closest_mm_median']:.2f} mm | train 9cm {c['successes']}/{c['episodes']} "
                  f"| kl {row['kl']:.4f} lr {row['actor_lr']:.1e} std {row['mean_std']:.3f} | "
                  f"{controls['training']} train + {controls['evaluation']} eval controls | {time.monotonic() - started:.0f}s",
                  flush=True)

    # Final checks on the last checkpoint.
    final, final_rows = evaluate(model, LEVELS)
    offset = torch.tensor(json.loads(PARENT_OFFSET.read_text())["models"]["0+d(0->1)"]["offset"], dtype=torch.float32)
    shifted, _ = evaluate(model, [CURRENT], offset=offset)
    sampled, _ = evaluate(model, [CURRENT], sampled_repeats=3)
    nine, nine_shift = final[str(CURRENT)]["successes"], shifted[str(CURRENT)]["successes"]
    retention_ok = all(final[str(f)]["successes"] >= 16 for f in LEVELS if f != CURRENT)
    verdict = ("learned" if nine >= 18 and nine_shift >= 15 and retention_ok
               else "failed" if nine < 10 else "partial")
    summary = dict(verdict=verdict, final=final, with_parent_update1_offset=shifted[str(CURRENT)],
                   sampled_3x=sampled[str(CURRENT)], curve=curve, controls=controls,
                   seconds=round(time.monotonic() - started, 1))
    R.atomic_json(out / "summary.json", summary)
    R.atomic_json(out / "final_rows.json", final_rows)
    R.atomic_json(out / "status.json", dict(state="stopped", verdict=verdict, controls=controls))
    for f in LEVELS:
        g = final[str(f)]
        print(f"final {f}: braked {g['successes']}/{g['episodes']} crossed {g['crossed']}/{g['episodes']} "
              f"closest {g['closest_mm_median']:.2f} mm "
              f"controls {g['controls_median']:.0f}", flush=True)
    print(f"final 9cm + parent offset: braked {nine_shift}/{args.episodes} | sampled: {sampled['0.75']['successes']}/{sampled['0.75']['episodes']}", flush=True)
    print(f"verdict: {verdict} | {controls} | wrote {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
