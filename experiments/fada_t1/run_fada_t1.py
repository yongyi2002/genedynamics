"""Local CPU rebuild of the FADA cross-embodiment pipeline on T1 (obstacle_transfer).

This is NOT Hector's frozen recipe. It reuses the repository's FADA building
blocks (Planner-IDM model, two-pass trainer, oracle-shadow DAgger, B-log target
records, IDM adapter) and stitches them into one self-contained run:

  teacher  : scripted Panda teacher (PublicTeacher, recipe="upper_clearance")
  bc       : two-pass Planner-IDM training on teacher windows
  dagger   : oracle-shadow DAgger rounds on Panda (student/teacher mixture)
  source   : closed-loop source check on Panda
  logs     : reward-free B-log records on xArm7, collected by the frozen source student
  adapt    : freeze planner, adapt IDM only (full vs LoRA) for 30/60/120 s budgets
  evaluate : closed-loop xArm7 evaluation of every checkpoint + scripted references

Every stage writes into results/_local/fada_t1/<run>/<stage>/ and is skipped
when its summary already exists, so the script can be re-run after an interrupt.

Usage:
  JAX_PLATFORMS=cpu python experiments/fada_t1/run_fada_t1.py --run v0 [--stages all]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from genedynamics.envs.adapters.transfer_task import instantiate_task
from genedynamics.solvers.single.fada import FADASolver
from genedynamics.solvers.single.fada.learning.source_training import (
    SourceTaskPolicy, collect_full_dagger, save_source_episode,
)
from genedynamics.solvers.single.fada.learning.task_training import (
    TaskPlannerIDMTrainer, TaskWindowDataset, collect_target_records, portable_history,
    released_model_config, sample_dataset, source_statistics,
)
from genedynamics.solvers.single.fada.learning.trainer import FADAIDMAdapter, IDMAdaptationConfig
from genedynamics.tasks.transfer.controllers.obstacle_feedback import PublicObstacleFeedbackPolicy
from genedynamics.tasks.transfer.runtime import MechanismSpec
from genedynamics.tasks.transfer.teachers import PublicTeacher

TASK = "T1"
TEACHER_RECIPE = "upper_clearance"
HISTORY, HORIZON = 30, 6
SOURCE_MECH = MechanismSpec(servo_gain=1.0, delay_steps=0, payload_mass=0.5)
# Development target cells declared in genedynamics/tasks/transfer/protocol.py.
TARGET_MECHS = {
    "nominal": MechanismSpec(servo_gain=1.0, delay_steps=0, payload_mass=0.5),
    "shifted": MechanismSpec(servo_gain=0.65, delay_steps=3, payload_mass=0.8),
}
BUDGETS = (30, 60, 120)
METHODS = ("full", "lora")

# Disjoint seed blocks per stage, so no reset is reused across stages.
SEEDS = dict(teacher=21000000, teacher_val=21100000, dagger=21200000, source_eval=21300000,
             logs=21400000, target_eval=21500000, select=21600000, heldout=21700000,
             rerank=21800000)

# "goal" = 14-D command (goal pose + mode); "memory" = 67-D command that appends the
# public controller memory (route phase, tracking integral, start poses) as in
# genedynamics.tasks.transfer.observation.PublicControllerMemory.
CONTEXT = "goal"
# "generic" = PublicControllerMemory (Panda routes) on every robot; "knownbody" = Hector's
# public-T1-knownbody-memory-v2 on xArm7 (xArm7 feedback-controller routes; Panda unchanged).
MEMORY = "generic"
# Diagnostic only (not native FADA): exploration noise on B-log linear/angular velocity
# commands, as a fraction of the action bound, held for BLOG_NOISE_HOLD control ticks.
BLOG_NOISE, BLOG_NOISE_HOLD = 0.0, 10

# Task hooks. The defaults are the T1 setup; experiments/fada_t3/run_fada_t3.py
# replaces them (and TASK, SEEDS, teacher_factory) to run the same pipeline on T3.
RESULTS_ROOT = Path("results/_local/fada_t1")
REFERENCE_NAME = "obstacle_feedback (scripted)"
TARGET_ROBOT = "xarm7"


def reference_policy(task, mode):
    """Scripted target-side reference controller reported next to FADA."""
    return PublicObstacleFeedbackPolicy(task.spec, modes=[mode])


def noise_bounds(task):
    """Action bounds that scale the diagnostic B-log exploration noise."""
    from genedynamics.tasks.transfer.controllers.obstacle_feedback import OBSTACLE_BOUNDS
    return OBSTACLE_BOUNDS


# Policy-owned action decoder stored in every checkpoint (see bind_source_action in
# genedynamics/solvers/single/fada/learning/source_training.py). None keeps the
# continuous 13-D action (T1). ACTION_DECODER_FACTORY(root) builds it from the
# teacher bank once the teacher stage exists.
ACTION_DECODER = None
ACTION_DECODER_FACTORY = None


def with_decoder(checkpoint):
    if ACTION_DECODER is not None:
        checkpoint.setdefault("genedynamics_task_adapter", {})["action_decoder"] = dict(ACTION_DECODER)
    return checkpoint


def memory_factory():
    """Public controller memory for the 67-D command chart.

    guide_observation.public_memory returns the frozen PublicControllerMemory for T1/T3,
    GuidePublicMemory for T2 and the T3 recovery memory for T4.
    """
    if MEMORY == "knownbody":
        from genedynamics.tasks.transfer.controllers.fada.obstacle import obstacle_body_memory
        return obstacle_body_memory
    from genedynamics.tasks.transfer.guide_observation import public_memory
    return public_memory


def context_sequence_factory():
    if MEMORY == "knownbody":
        from genedynamics.tasks.transfer.controllers.fada.obstacle import body_context_sequence
        return body_context_sequence
    from genedynamics.tasks.transfer.guide_observation import context_sequence
    return context_sequence


def with_context(row, public_rows_or_arrays, mode, spec):
    """Append the public controller-memory sequence to a trajectory's command chart."""
    if CONTEXT != "memory":
        return row
    context_sequence = context_sequence_factory()
    arrays = public_rows_or_arrays
    if isinstance(arrays, list):
        arrays = {key: np.concatenate([p[key] for p in arrays]) for key in arrays[0]}
    row.current_command = np.concatenate(
        (row.current_command, context_sequence(arrays, spec, mode)), axis=-1).astype(np.float32)
    return row


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def no_guard():
    return None


class T1PhaseTeacher(PublicTeacher):
    """PublicTeacher exposing its waypoint index as `memory.phase`.

    collect_full_dagger records the expert phase of every shadow branch; the T1
    route teacher tracks progress with `waypoint` instead of a behavior memory.
    """

    @property
    def memory(self):
        from types import SimpleNamespace
        return SimpleNamespace(phase=np.array([self.waypoint]))


def teacher_factory(task, mode):
    return T1PhaseTeacher(task, mode=mode, recipe=TEACHER_RECIPE)


# ---------------------------------------------------------------- teacher ---
def collect_teacher(task_seed, mode, output):
    """One scripted Panda episode, saved with the repository's episode format."""
    task = instantiate_task(TASK, robot="panda", mechanism_spec=SOURCE_MECH, seed=task_seed, history_len=HISTORY)
    task.source_accounting_role = "teacher_collection"
    task.reset((task_seed,), seed=task_seed)
    task.set_modes(mode)
    teacher = teacher_factory(task, mode)
    public, actions = [task.observe()], []
    while task.state.status[0] == 0:
        action = teacher.act(task.observe())
        result = task.step(action)
        actions.append(action.copy())
        public.append(result.observation)
    return save_source_episode(output, task, public, actions, mode=mode, role="source_teacher")


def teacher_mode_stride(per_mode):
    """Seed offset between the two modes: 100 as before, wider when a mode needs more than 100 seeds."""
    return 100 if per_mode <= 100 else 10000


def stage_teacher(root, args):
    done = root / "teacher" / "summary.json"
    if done.exists():
        return read_json(done)
    rows = []
    for split, base, per_mode in (("train", SEEDS["teacher"], args.teacher_per_mode),
                                  ("val", SEEDS["teacher_val"], args.teacher_val_per_mode)):
        if per_mode > 10000:
            raise ValueError("teacher_per_mode above 10000 would reach the next seed block")
        for mode in (0, 1):
            for index in range(per_mode):
                seed = base + teacher_mode_stride(per_mode) * mode + index
                out = root / "teacher" / split / f"mode{mode}_seed{seed}"
                _, report = collect_teacher(seed, mode, out)
                outcome = report["evaluation"]["outcomes"]
                rows.append(dict(split=split, mode=mode, seed=seed, path=str(out / "episode.npz"),
                                 success=report["evaluation"]["successes"] == 1, outcomes=outcome))
                log(f"[teacher] {split} mode{mode} seed{seed}: {outcome}")
    summary = dict(episodes=rows, train_success=float(np.mean([r["success"] for r in rows if r["split"] == "train"])))
    write_json(done, summary)
    return summary


def load_teacher_rows(root, split):
    """Successful teacher episodes whose physically observed route matches the requested mode."""
    from genedynamics.solvers.single.fada.learning.source_training import load_saved_episode
    summary = read_json(root / "teacher" / "summary.json")
    rows = []
    for row in summary["episodes"]:
        if row["split"] != split or not row["success"]:
            continue
        report = read_json(Path(row["path"]).parent / "report.json")
        if report.get("observed_mode") != row["mode"]:
            continue
        trajectory = load_saved_episode(row["path"], report["episode_sha256"])
        if CONTEXT == "memory":
            with np.load(row["path"]) as data:
                arrays = {key[len("public."):]: np.array(data[key]) for key in data.files if key.startswith("public.")}
            spec = instantiate_task(TASK, robot="panda", history_len=HISTORY).spec
            trajectory = with_context(trajectory, arrays, row["mode"], spec)
        rows.append(trajectory)
    return rows


# ------------------------------------------------------------- bc / dagger ---
PLANNER_OBS_LOSS_COEF = 0.0  # overwritten from --planner-obs-loss-coef in main()


def build_trainer(train_rows):
    task = instantiate_task(TASK, robot="panda", history_len=HISTORY)
    cfg = released_model_config(train_rows[0].obs.shape[-1], history_len=HISTORY, pred_horizon=HORIZON,
                                cmd_dim=train_rows[0].current_command.shape[-1])
    return TaskPlannerIDMTrainer(cfg, source_statistics(train_rows, task=task), device="cpu",
                                 planner_obs_loss_coef=PLANNER_OBS_LOSS_COEF)


def mixed_batch(offline, shadows, batch_size, shadow_fraction):
    """Offline teacher windows plus oracle-shadow DAgger labels (local design choice)."""
    if not shadows or shadow_fraction <= 0:
        return sample_dataset(offline, batch_size)
    n_shadow = max(1, int(round(batch_size * shadow_fraction)))
    batches = [sample_dataset(offline, batch_size - n_shadow)]
    ids = torch.randint(len(shadows), (n_shadow,)).tolist()
    batches.append({key: torch.stack([shadows[i][key] for i in ids]) for key in shadows[0]})
    return {key: torch.cat([b[key] for b in batches]) for key in batches[0]}


def train_updates(trainer, offline, shadows, updates, batch_size, shadow_fraction, tag):
    started = time.monotonic()
    curve = []
    for update in range(1, updates + 1):
        metrics = trainer.step(mixed_batch(offline, shadows, batch_size, shadow_fraction))
        if not all(np.isfinite(v) for v in metrics.values()):
            raise RuntimeError(f"non-finite loss in {tag}")
        if update % 250 == 0 or update == updates:
            curve.append(dict(update=update, **metrics))
            log(f"[{tag}] update {update}/{updates} idm={metrics['idm_action_loss']:.4f} "
                f"planner={metrics['planner_via_idm_action_loss']:.4f} ({time.monotonic() - started:.0f}s)")
    return curve


def stage_bc(root, args):
    out = root / "bc"
    if (out / "summary.json").exists():
        return torch.load(out / "checkpoint.pt", weights_only=False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rows = load_teacher_rows(root, "train")
    if not rows:
        raise RuntimeError("no successful teacher episodes to train on")
    trainer = build_trainer(rows)
    offline = TaskWindowDataset(rows, history_len=HISTORY, pred_horizon_k=HORIZON)
    curve = train_updates(trainer, offline, [], args.bc_updates, args.batch_size, 0.0, "bc")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(trainer.get_training_state(), out / "training_state.pt")
    checkpoint = with_decoder(trainer.checkpoint())
    torch.save(checkpoint, out / "checkpoint.pt")
    write_json(out / "summary.json", dict(windows=len(offline), episodes=len(rows), curve=curve))
    return checkpoint


def selected_checkpoint_path(root, args):
    """Reranked round if available, else best DAgger round on the selection seeds."""
    for name in ("reranked.json", "selected.json"):
        selection = root / "dagger" / name
        if selection.exists():
            return Path(read_json(selection)["checkpoint"])
    return root / "dagger" / f"round{args.dagger_rounds}" / "checkpoint.pt"


def select_round(root, args):
    rows = []
    for r in range(1, args.dagger_rounds + 1):
        summary = read_json(root / "dagger" / f"round{r}" / "summary.json")
        rows.append((summary.get("selection_successes", -1), r))
    successes, best = max(rows)
    choice = dict(round=best, selection_successes=successes, selection_episodes=args.select_episodes,
                  checkpoint=str(root / "dagger" / f"round{best}" / "checkpoint.pt"),
                  per_round={f"round{r}": s for s, r in sorted(rows, key=lambda x: x[1])})
    write_json(root / "dagger" / "selected.json", choice)
    log(f"[dagger] selected round {best} ({successes}/{args.select_episodes} on selection seeds)")
    return torch.load(choice["checkpoint"], weights_only=False)


def stage_dagger(root, args):
    out = root / "dagger"
    final = out / f"round{args.dagger_rounds}" / "checkpoint.pt"
    if final.exists():
        return select_round(root, args)
    rows = load_teacher_rows(root, "train")
    offline = TaskWindowDataset(rows, history_len=HISTORY, pred_horizon_k=HORIZON)
    trainer = build_trainer(rows)
    trainer.restore_training_state(torch.load(root / "bc" / "training_state.pt", weights_only=False))
    shadows = []
    # Teacher mixture anneals to 0 over the first `anneal` rounds; later rounds are pure student.
    anneal = min(args.dagger_anneal_rounds or args.dagger_rounds, args.dagger_rounds)
    probabilities = np.concatenate([np.linspace(args.dagger_teacher_start, 0.0, anneal),
                                    np.zeros(args.dagger_rounds - anneal)])
    for round_index in range(1, args.dagger_rounds + 1):
        round_dir = out / f"round{round_index}"
        if (round_dir / "checkpoint.pt").exists():
            trainer.restore_training_state(torch.load(round_dir / "training_state.pt", weights_only=False))
            shadows = torch.load(round_dir / "shadows.pt", weights_only=False)
            continue
        # collect_full_dagger takes the continuous checkpoint and attaches student_decoder itself.
        checkpoint = trainer.checkpoint()
        beta = float(probabilities[round_index - 1])
        episodes = []
        for index in range(args.dagger_episodes_per_round):
            mode = index % 2
            seed = SEEDS["dagger"] + 1000 * round_index + index
            np.random.seed(seed)
            _, labels, report = collect_full_dagger(
                TASK, checkpoint, seed=seed, mode=mode, teacher_probability=beta,
                output=round_dir / "episodes" / f"mode{mode}_seed{seed}", device="cpu", guard=no_guard,
                teacher_factory=teacher_factory, student_decoder=ACTION_DECODER,
                memory_factory=memory_factory() if CONTEXT == "memory" else None,
                context_sequence_factory=context_sequence_factory() if CONTEXT == "memory" else None)
            shadows.extend(labels)
            outcome = report["evaluation"]["outcomes"]
            episodes.append(dict(seed=seed, mode=mode, labels=len(labels), outcomes=outcome))
            log(f"[dagger] round {round_index} beta={beta:.2f} mode{mode} seed{seed}: "
                f"{len(labels)} labels, {outcome}")
        curve = train_updates(trainer, offline, shadows, args.dagger_updates, args.batch_size,
                              args.shadow_fraction, f"dagger r{round_index}")
        round_dir.mkdir(parents=True, exist_ok=True)
        torch.save(shadows, round_dir / "shadows.pt")
        torch.save(trainer.get_training_state(), round_dir / "training_state.pt")
        round_checkpoint = with_decoder(trainer.checkpoint())
        torch.save(round_checkpoint, round_dir / "checkpoint.pt")
        # Closed-loop check on held-out selection seeds (never the source/target test seeds).
        seeds, modes = eval_seeds(SEEDS["select"], args.select_episodes)
        selection = rollout_policy(round_checkpoint, "panda", SOURCE_MECH, seeds, modes)
        log(f"[dagger] round {round_index} selection: {selection['successes']}/{args.select_episodes} "
            f"{selection['outcomes']}")
        write_json(round_dir / "summary.json", dict(teacher_probability=beta, episodes=episodes,
                                                     total_shadow_labels=len(shadows), curve=curve,
                                                     selection_successes=int(selection["successes"]),
                                                     selection_outcomes=selection["outcomes"]))
    return select_round(root, args)


def per_mode(evaluation):
    return {k: float(v) for k, v in evaluation.get("group_constrained_success", {}).items()}


def stage_heldout(root, args):
    """Rerank the top-k selection rounds on a second seed block, then report the winner
    (and the v2-style baseline round, if any) on the held-out block. The held-out block is
    never used for any choice."""
    done = root / "heldout" / "summary.json"
    if done.exists():
        return read_json(done)
    rows = []
    for r in range(1, args.dagger_rounds + 1):
        summary = read_json(root / "dagger" / f"round{r}" / "summary.json")
        rows.append((summary.get("selection_successes", -1), r))
    top = [r for _, r in sorted(rows, reverse=True)[:args.rerank_top]]
    seeds, modes = eval_seeds(SEEDS["rerank"], args.rerank_episodes)
    rerank = {}
    for r in top:
        ck = torch.load(root / "dagger" / f"round{r}" / "checkpoint.pt", weights_only=False)
        result = rollout_policy(ck, "panda", SOURCE_MECH, seeds, modes)
        rerank[r] = dict(successes=int(result["successes"]), per_mode=per_mode(result))
        log(f"[heldout] rerank round {r}: {result['successes']}/{args.rerank_episodes} {per_mode(result)}")
    best = max(top, key=lambda r: (rerank[r]["successes"], r))
    write_json(root / "dagger" / "reranked.json",
               dict(round=best, checkpoint=str(root / "dagger" / f"round{best}" / "checkpoint.pt"),
                    rerank_episodes=args.rerank_episodes,
                    rerank={f"round{r}": v for r, v in rerank.items()}))
    report_rounds = sorted({best, *args.heldout_also})
    seeds, modes = eval_seeds(SEEDS["heldout"], args.heldout_episodes)
    heldout = {}
    for r in report_rounds:
        ck = torch.load(root / "dagger" / f"round{r}" / "checkpoint.pt", weights_only=False)
        result = rollout_policy(ck, "panda", SOURCE_MECH, seeds, modes)
        heldout[f"round{r}"] = dict(successes=int(result["successes"]), episodes=args.heldout_episodes,
                                    per_mode=per_mode(result), outcomes=result["outcomes"])
        log(f"[heldout] round {r}: {result['successes']}/{args.heldout_episodes} "
            f"{per_mode(result)} {result['outcomes']}")
    summary = dict(chosen_round=best, rerank=rerank, heldout=heldout)
    write_json(done, summary)
    return summary


def link_parent_run(root, parent_name, rounds):
    """Reuse the parent run's teacher data, BC model and first `rounds` DAgger rounds."""
    parent = (RESULTS_ROOT / parent_name).resolve()
    links = [("teacher", parent / "teacher"), ("bc", parent / "bc")]
    links += [(f"dagger/round{r}", parent / "dagger" / f"round{r}") for r in range(1, rounds + 1)]
    for rel, target in links:
        if not target.exists():
            raise RuntimeError(f"parent run is missing {target}")
        link = root / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    log(f"continuing from {parent_name}: linked teacher, bc and DAgger rounds 1..{rounds}")


# ------------------------------------------------------------- evaluation ---
def rollout_policy(checkpoint, robot, mechanism, seeds, modes):
    """Batched closed-loop evaluation of a FADA checkpoint; returns per-episode outcomes."""
    task = instantiate_task(TASK, robot=robot, mechanism_spec=mechanism, seed=seeds[0], history_len=HISTORY)
    task.reset(tuple(seeds), seed=seeds[0])
    task.set_modes(list(modes))
    policy = SourceTaskPolicy.from_checkpoint(checkpoint, task=task, device="cpu",
                                              memory_factory=memory_factory())
    for _ in range(task.config.timeout_steps):
        result = task.step(policy.act(portable_history(task)))
        if result.done.all():
            break
    return task.evaluate()


def rollout_scripted(kind, robot, mechanism, seeds, modes):
    """Scripted reference controllers, one episode at a time."""
    outcomes = {}
    for seed, mode in zip(seeds, modes):
        task = instantiate_task(TASK, robot=robot, mechanism_spec=mechanism, seed=seed, history_len=HISTORY)
        task.reset((seed,), seed=seed)
        task.set_modes(mode)
        if kind == "teacher":
            act = teacher_factory(task, mode).act
            get = task.observe
        else:
            policy = reference_policy(task, mode)
            act, get = policy.act, task.observe
        while task.state.status[0] == 0:
            task.step(act(get()))
        for key, value in task.evaluate()["outcomes"].items():
            outcomes[key] = outcomes.get(key, 0) + value
    return dict(outcomes=outcomes, successes=outcomes.get("success", 0), requested_episodes=len(seeds))


def eval_seeds(base, count):
    seeds = [base + i for i in range(count)]
    modes = [i % 2 for i in range(count)]
    return seeds, modes


def stage_source(root, args, checkpoint):
    done = root / "source" / "summary.json"
    if done.exists():
        return read_json(done)
    seeds, modes = eval_seeds(SEEDS["source_eval"], args.eval_episodes)
    result = dict(
        fada_student=rollout_policy(checkpoint, "panda", SOURCE_MECH, seeds, modes),
        bc_only=rollout_policy(with_decoder(torch.load(root / "bc" / "checkpoint.pt", weights_only=False)),
                               "panda", SOURCE_MECH, seeds, modes),
        teacher=rollout_scripted("teacher", "panda", SOURCE_MECH, seeds, modes),
    )
    for name, row in result.items():
        log(f"[source] panda {name}: {row['successes']}/{row['requested_episodes']} {row['outcomes']}")
    write_json(done, result)
    return result


# ------------------------------------------------------------ target logs ---
def collect_records_with_memory(task, checkpoint, *, seconds, seed):
    """B-log self-rollouts for memory-context checkpoints (mirrors collect_target_records).

    The frozen source student acts through SourceTaskPolicy, which maintains the
    public controller memory; recorded commands carry the same 67-D chart.
    No reward, teacher or hidden mechanism is consumed.
    """
    from genedynamics.solvers.single.fada.learning.task_training import TaskTrajectory, portable_observation
    target_steps = int(np.ceil(seconds / task.config.control_dt))
    trajectories, mode, generation = [], 0, 0
    policy = SourceTaskPolicy.from_checkpoint(checkpoint, task=task, device="cpu",
                                              memory_factory=memory_factory())

    def start(episode_seed, episode_mode):
        task.reset((episode_seed,), seed=episode_seed)
        task.set_modes(episode_mode)
        policy.reset()
        return [task.observe()], []

    bounds = noise_bounds(task)
    noise_rng = np.random.default_rng(seed)
    noise = np.zeros(13, dtype=np.float32)
    public_rows, actions = start(seed, mode)
    for control in range(target_steps):
        action = policy.act(portable_history(task))[0]
        if BLOG_NOISE > 0:
            if control % BLOG_NOISE_HOLD == 0:
                noise[:6] = noise_rng.normal(0.0, BLOG_NOISE, 6) * bounds[:6]
            action = np.clip(action + noise, -bounds, bounds).astype(np.float32)
        result = task.step(action)
        actions.append(action.copy())
        public_rows.append(result.observation)
        if result.done[0] or control + 1 == target_steps:
            obs = np.concatenate([portable_observation(row) for row in public_rows])
            previous = np.concatenate([row["previous_action"] for row in public_rows])
            command = np.concatenate([np.concatenate((row["goal_position"], row["goal_rotation"].reshape(1, 9),
                                                      np.eye(2, dtype=np.float32)[mode][None]), axis=-1)
                                      for row in public_rows])
            row = TaskTrajectory(obs, np.asarray(actions), command, previous, "unrewarded_target_B_log")
            trajectories.append(with_context(row, public_rows, mode, task.spec))
            if control + 1 < target_steps:
                generation += 1
                mode = 1 - mode
                public_rows, actions = start(seed + generation, mode)
    audit = {"protocol": "B-log", "reward_access": False, "target_expert_access": False,
             "requested_seconds": float(seconds), "accounting": dict(task.lifetime_accounting),
             "episodes": task.evaluate(), "control_policy": "frozen source Planner-IDM student with public memory",
             "exploration_noise": dict(fraction_of_bound=BLOG_NOISE, hold_ticks=BLOG_NOISE_HOLD, dims="0:6")}
    return trajectories, audit


def stage_logs(root, args, checkpoint):
    out = root / "logs"
    done = out / "summary.json"
    if done.exists():
        return read_json(done)
    summary = {}
    for mech_index, (mech_name, mechanism) in enumerate(TARGET_MECHS.items()):
        for budget in BUDGETS:
            seed = SEEDS["logs"] + 10000 * mech_index + 100 * budget
            task = instantiate_task(TASK, robot=TARGET_ROBOT, mechanism_spec=mechanism, seed=seed, history_len=HISTORY)
            if CONTEXT == "memory":
                records, audit = collect_records_with_memory(task, checkpoint, seconds=float(budget), seed=seed)
            else:
                solver = FADASolver.from_checkpoint(checkpoint, device="cpu")
                records, audit = collect_target_records(task, solver, seconds=float(budget), seed=seed)
            out.mkdir(parents=True, exist_ok=True)
            torch.save(records, out / f"{mech_name}_{budget}s.pt")
            summary[f"{mech_name}_{budget}s"] = dict(seed=seed, trajectories=len(records),
                                                     controls=int(sum(len(r.actions) for r in records)),
                                                     audit=audit)
            log(f"[logs] {TARGET_ROBOT} {mech_name} {budget}s: {len(records)} trajectories, "
                f"{summary[f'{mech_name}_{budget}s']['controls']} controls")
    write_json(done, summary)
    return summary


# ------------------------------------------------------------------ adapt ---
def stage_adapt(root, args, checkpoint):
    out = root / "adapt"
    results = {}
    for mech_name in TARGET_MECHS:
        for budget in BUDGETS:
            records = torch.load(root / "logs" / f"{mech_name}_{budget}s.pt", weights_only=False)
            data = TaskWindowDataset(records, history_len=HISTORY, pred_horizon_k=HORIZON)
            for method in METHODS:
                name = f"{mech_name}_{budget}s_{method}"
                target = out / name
                if (target / "summary.json").exists():
                    results[name] = read_json(target / "summary.json")
                    continue
                torch.manual_seed(args.seed)
                adapter = FADAIDMAdapter(checkpoint, device="cpu", config=IDMAdaptationConfig(finetune_method=method))
                planner_before = {k: v.clone() for k, v in adapter.model.planner.state_dict().items()}
                started, curve = time.monotonic(), []
                for update in range(1, args.adapt_updates + 1):
                    metrics = adapter.step(sample_dataset(data, args.batch_size))
                    if update % 250 == 0 or update == args.adapt_updates:
                        curve.append(dict(update=update, **{k: float(v) for k, v in metrics.items()}))
                planner_frozen = all(torch.equal(planner_before[k], v)
                                     for k, v in adapter.model.planner.state_dict().items())
                target.mkdir(parents=True, exist_ok=True)
                torch.save(adapter.export_checkpoint(), target / "checkpoint.pt")
                summary = dict(windows=len(data), method=method, planner_frozen=planner_frozen,
                               wall_s=round(time.monotonic() - started, 1), curve=curve)
                write_json(target / "summary.json", summary)
                results[name] = summary
                log(f"[adapt] {name}: {len(data)} windows, planner_frozen={planner_frozen}, "
                    f"{summary['wall_s']}s, last={curve[-1]}")
    return results


# --------------------------------------------------------------- evaluate ---
def stage_evaluate(root, args, checkpoint):
    done = root / f"evaluate{args.eval_tag}" / "summary.json"
    if done.exists():
        return read_json(done)
    seeds, modes = eval_seeds(SEEDS["target_eval"], args.eval_episodes)
    table = {}
    for mech_name, mechanism in TARGET_MECHS.items():
        rows = {
            "teacher (scripted, no adaptation)": rollout_scripted("teacher", TARGET_ROBOT, mechanism, seeds, modes),
            REFERENCE_NAME: rollout_scripted("feedback", TARGET_ROBOT, mechanism, seeds, modes),
            "FADA source student, 0 s": rollout_policy(checkpoint, TARGET_ROBOT, mechanism, seeds, modes),
        }
        for budget in BUDGETS:
            for method in METHODS:
                ckpt = torch.load(root / "adapt" / f"{mech_name}_{budget}s_{method}" / "checkpoint.pt", weights_only=False)
                rows[f"FADA {method}, {budget} s"] = rollout_policy(ckpt, TARGET_ROBOT, mechanism, seeds, modes)
        for name, row in rows.items():
            log(f"[evaluate] {TARGET_ROBOT} {mech_name:8s} {name:36s} {row['successes']}/{row['requested_episodes']} "
                f"{row['outcomes']} {per_mode(row)}")
        table[mech_name] = {name: dict(successes=row["successes"], requested=row["requested_episodes"],
                                       outcomes=row["outcomes"], per_mode=per_mode(row))
                            for name, row in rows.items()}
    write_json(done, dict(seeds=seeds, modes=modes, table=table))
    return table


# ------------------------------------------------------------------- main ---
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="v0")
    parser.add_argument("--stages", default="all",
                        help="comma list of teacher,bc,dagger,heldout,source,logs,adapt,evaluate or 'all'")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--teacher-per-mode", type=int, default=12)
    parser.add_argument("--teacher-val-per-mode", type=int, default=2)
    parser.add_argument("--bc-updates", type=int, default=3000)
    parser.add_argument("--dagger-rounds", type=int, default=4)
    parser.add_argument("--dagger-episodes-per-round", type=int, default=6)
    parser.add_argument("--dagger-updates", type=int, default=1500)
    parser.add_argument("--dagger-teacher-start", type=float, default=0.5)
    parser.add_argument("--shadow-fraction", type=float, default=0.5)
    parser.add_argument("--adapt-updates", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--planner-obs-loss-coef", type=float, default=0.0)
    parser.add_argument("--context", choices=("goal", "memory"), default="goal")
    parser.add_argument("--select-episodes", type=int, default=8)
    parser.add_argument("--memory", choices=("generic", "knownbody"), default="generic",
                        help="target-side public memory for --context memory")
    parser.add_argument("--eval-tag", default="", help="suffix for the evaluate output directory")
    parser.add_argument("--blog-noise", type=float, default=0.0,
                        help="diagnostic B-log exploration noise (fraction of velocity bounds)")
    parser.add_argument("--blog-noise-hold", type=int, default=10)
    parser.add_argument("--continue-from", help="parent run whose DAgger rounds are reused")
    parser.add_argument("--continue-rounds", type=int, default=0,
                        help="how many parent rounds to reuse (they keep their own beta)")
    parser.add_argument("--dagger-anneal-rounds", type=int,
                        help="rounds over which beta anneals to 0 (default: all rounds)")
    parser.add_argument("--rerank-top", type=int, default=3)
    parser.add_argument("--rerank-episodes", type=int, default=16)
    parser.add_argument("--heldout-episodes", type=int, default=32)
    parser.add_argument("--heldout-also", type=int, nargs="*", default=[],
                        help="extra rounds to report on the held-out block")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    global PLANNER_OBS_LOSS_COEF, CONTEXT, MEMORY, BLOG_NOISE, BLOG_NOISE_HOLD
    PLANNER_OBS_LOSS_COEF = args.planner_obs_loss_coef
    CONTEXT = args.context
    MEMORY = args.memory
    BLOG_NOISE, BLOG_NOISE_HOLD = args.blog_noise, args.blog_noise_hold

    root = RESULTS_ROOT / args.run
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "args.json", vars(args))
    wanted = {"teacher", "bc", "dagger", "heldout", "source", "logs", "adapt", "evaluate"} \
        if args.stages == "all" else set(args.stages.split(","))
    if args.continue_from:
        link_parent_run(root, args.continue_from, args.continue_rounds)
    log(f"run={args.run} stages={sorted(wanted)} output={root}")

    if "teacher" in wanted:
        summary = stage_teacher(root, args)
        log(f"[teacher] train success rate {summary['train_success']:.2f}")
    global ACTION_DECODER
    if ACTION_DECODER_FACTORY is not None and (root / "teacher" / "summary.json").exists():
        ACTION_DECODER = ACTION_DECODER_FACTORY(root)
        write_json(root / "action_decoder.json", ACTION_DECODER)
        log(f"action decoder: {ACTION_DECODER}")
    if "bc" in wanted:
        stage_bc(root, args)
    checkpoint = None
    if "dagger" in wanted:
        checkpoint = stage_dagger(root, args)
    if "heldout" in wanted:
        stage_heldout(root, args)
        checkpoint = None  # reload the reranked choice below
    final = selected_checkpoint_path(root, args)
    if checkpoint is None and final.exists():
        checkpoint = torch.load(final, weights_only=False)
    if checkpoint is None and wanted & {"source", "logs", "adapt", "evaluate"}:
        raise RuntimeError("source checkpoint missing: run the dagger stage first")
    if "source" in wanted:
        stage_source(root, args, checkpoint)
    if "logs" in wanted:
        stage_logs(root, args, checkpoint)
    if "adapt" in wanted:
        stage_adapt(root, args, checkpoint)
    if "evaluate" in wanted:
        stage_evaluate(root, args, checkpoint)
    log("done")


if __name__ == "__main__":
    main()
