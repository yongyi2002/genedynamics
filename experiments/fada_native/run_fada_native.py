"""FADA baseline, revised recipe that follows the FADA paper and release more closely.

Differences from the original local pipeline (experiments/fada_t1/run_fada_t1.py, kept
unchanged as the "current FADA" comparison row):

  source data     : scripted task teacher (task-adapted oracle) and oracle-shadow DAgger;
                    with --source-dynamics moderate (default) every teacher and DAgger
                    episode on the source arm draws a moderate mechanism perturbation
                    (servo gain 0.85-1.15, delay 0-1 steps, payload 0.4-0.6 kg), disjoint
                    from the target shifted cell. Selection, rerank and held-out checks stay
                    on the nominal source mechanism.
  source training : NativeRoutedTaskPlannerIDMTrainer with sample_native_source_batches.
                    The planner is supervised only by teacher windows and oracle-shadow
                    labels on visited states (through the frozen IDM). The IDM is also
                    trained on the trajectories actually executed during DAgger
                    (successes and failures alike). planner_obs_loss_coef defaults to 0;
                    the paper has no planner future-observation loss.
  source checks   : besides closed-loop success, IDM first-action error with the true
                    future, the action gap when the planner future replaces it, and
                    closed-loop success on the source arm under the shifted mechanism.
  target data     : one reward-free collection per mechanism and mode by the unadapted
                    source student. Budgets of 30/60/120 s are split evenly between the
                    two modes and taken as per-mode nested prefixes; reset preparation
                    controls (non-zero on T4) and failed episodes count toward the budget.
  adaptation      : --adapt-preset paper (default): 800 steps, lr 3e-4, batch 4096 (FADA
                    paper, Appendix B.3); release: 100 steps, lr 1e-4, batch 4096 (release
                    code defaults). Weight decay 1e-3, gradient clip 0.5 and the LoRA target
                    scope encoder_decoder_qkv are not stated in the paper and use the release
                    defaults. LoRA r=8, alpha=16, dropout=0.05 is the main variant and full
                    IDM the comparison; only the first executed action is supervised.
  bookkeeping     : every stage writes a fingerprint (configuration, seeds, upstream
                    checkpoint hashes) and refuses to reuse an artifact whose fingerprint
                    differs; evaluation results are stored per split; each invocation is
                    appended to invocations.jsonl.
  instances       : --instance k offsets every training and collection seed block by
                    k x 10,000,000 and derives the training RNG seed seed + 1009 k (model
                    initialization, sampling, dropout, LoRA). Dev and test seeds are shared.

Usage:
  JAX_PLATFORMS=cpu python experiments/fada_native/run_fada_native.py --task t1 --run r1 --instance 0 --eval-split dev
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent

# Final test seed blocks, shared by every instance and never used for any choice.
# 21900000 and 21900001 were consumed by an early smoke run and are treated as dev only.
TEST_SEED_BASE = {"t1": 21970000, "t2": 22970000, "t3": 23970000, "t4": 24970000}
SOURCE_DEV_OFFSET = 50000   # same-arm dynamics check: select block + this offset
INSTANCE_STRIDE = 10_000_000
# Release DAgger seeds live in their own block, task block + 4M (t1: 25M .. 26M), far from every
# selection, rerank, held-out, log, dev and test block. Each collection job owns `rollout_steps`
# consecutive seeds (an episode lasts at least one control step), so jobs never share a seed.
RELEASE_DAGGER_OFFSET = 4_000_000
TRAIN_SEED_STRIDE = 1009
ADAPT_PRESETS = {
    "paper": dict(steps=800, learning_rate=3e-4, batch_size=4096, weight_decay=1e-3, grad_clip=0.5),
    "release": dict(steps=100, learning_rate=1e-4, batch_size=4096, weight_decay=1e-3, grad_clip=0.5),
}
SOURCE_DYNAMICS = {
    "nominal": None,
    "moderate": dict(servo_gain=(0.85, 1.15), delay_steps=(0, 1), payload_mass=(0.4, 0.6)),
}

R = None  # shared pipeline module with task hooks, set in main()
ARGS = None


# ------------------------------------------------------------- utilities ---
def load_base(task):
    """Return the shared pipeline module with the task hooks of `task` applied."""
    if task == "t1":
        sys.path.insert(0, str(EXPERIMENTS / "fada_t1"))
        import run_fada_t1 as base
        return base
    path = EXPERIMENTS / f"fada_{task}" / f"run_fada_{task}.py"
    spec = importlib.util.spec_from_file_location(f"run_fada_{task}", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    module.configure()
    return sys.modules["run_fada_t1"]


def release_job_seed_base(iteration, env):
    """First seed of collection job (iteration, env); the job owns ARGS.rollout_steps seeds."""
    return R.SEEDS["release_dagger"] + ((iteration - 1) * ARGS.logical_envs + env) * ARGS.rollout_steps


def seed_plan():
    """Every seed interval [start, stop) this run can use, keyed by purpose."""
    seeds = R.SEEDS
    stride = R.teacher_mode_stride(ARGS.teacher_per_mode)
    plan = dict(
        teacher_train=(seeds["teacher"], seeds["teacher"] + stride + ARGS.teacher_per_mode),
        select=(seeds["select"], seeds["select"] + ARGS.select_episodes),
        source_dev=(seeds["select"] + SOURCE_DEV_OFFSET, seeds["select"] + SOURCE_DEV_OFFSET + ARGS.validate_episodes),
        rerank=(seeds["rerank"], seeds["rerank"] + ARGS.rerank_episodes),
        heldout=(seeds["heldout"], seeds["heldout"] + ARGS.heldout_episodes),
        logs=(seeds["logs"], seeds["logs"] + 10000 * len(R.TARGET_MECHS)),
        target_dev=(DEV_SEED_BASE, DEV_SEED_BASE + ARGS.eval_episodes),
        target_test=(ARGS.test_seed_base, ARGS.test_seed_base + ARGS.eval_episodes),
    )
    if ARGS.teacher_val_per_mode > 0:
        val_stride = R.teacher_mode_stride(ARGS.teacher_val_per_mode)
        plan["teacher_val"] = (seeds["teacher_val"], seeds["teacher_val"] + val_stride + ARGS.teacher_val_per_mode)
    if ARGS.source_recipe == "release":
        start = release_job_seed_base(1, 0)
        plan["dagger"] = (start, start + ARGS.dagger_rounds * ARGS.logical_envs * ARGS.rollout_steps)
    else:
        plan["dagger"] = (seeds["dagger"], seeds["dagger"] + 1000 * (ARGS.dagger_rounds + 1))
    if getattr(ARGS, "oracle_identity", None):
        plan["ppo_training"] = tuple(ARGS.oracle_identity["training_seed_interval"])
        qualification = ARGS.oracle_identity["qualification"]
        if qualification:
            plan["ppo_qualification"] = tuple(qualification["seed_interval"])
        plan["suboptimal"] = (seeds["teacher"] + 3_000_000, seeds["teacher"] + 4_000_000)
    return plan


def check_seed_plan(plan):
    """Stop before any work when two purposes would share a seed."""
    items = sorted(plan.items(), key=lambda item: item[1][0])
    clashes = [(a, b) for i, (a, (_, stop)) in enumerate(items) for b, (start, _) in items[i + 1:] if start < stop]
    if clashes:
        raise SystemExit("seed blocks overlap: " + ", ".join(f"{a}/{b} {plan[a]} {plan[b]}" for a, b in clashes))


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mech_dict(mechanism):
    return {key: getattr(mechanism, key) for key in ("servo_gain", "delay_steps", "payload_mass")}


def guarded(stage_dir, fingerprint):
    """Return True when `stage_dir` already holds a result with this exact fingerprint.

    A result with a different fingerprint is never reused: the run stops and names the
    differing keys, so a new --run (or a deliberate deletion) is required.
    """
    path = Path(stage_dir) / "fingerprint.json"
    if not path.exists():
        if Path(stage_dir).exists() and any(Path(stage_dir).iterdir()):
            raise RuntimeError(f"{stage_dir} holds artifacts without a fingerprint (older pipeline version); "
                               f"use a new --run or remove that directory")
        return False
    stored = json.loads(path.read_text())
    if stored != json.loads(json.dumps(fingerprint)):
        keys = sorted(k for k in set(stored) | set(fingerprint) if stored.get(k) != json.loads(json.dumps(fingerprint)).get(k))
        raise RuntimeError(f"{stage_dir} was produced with a different configuration (keys: {keys}); "
                           f"use a new --run or remove that directory")
    return True


def seal(stage_dir, fingerprint):
    Path(stage_dir).mkdir(parents=True, exist_ok=True)
    R.write_json(Path(stage_dir) / "fingerprint.json", fingerprint)


def base_fingerprint(stage):
    return dict(**({"oracle": ARGS.oracle_identity} if getattr(ARGS, "oracle_identity", None) else {}), stage=stage, task=ARGS.task, instance=ARGS.instance, train_seed=ARGS.train_seed,
                context=R.CONTEXT, memory=R.MEMORY, history=R.HISTORY, horizon=R.HORIZON,
                source_dynamics=ARGS.source_dynamics, interface=ARGS.interface,
                observation_chart=ARGS.observation_chart,
                idm_reads_command=ARGS.interface == "joint_conditioned")


def install_interface():
    """Route every command-building path through the selected interface."""
    if ARGS.interface == "task_space":
        return None
    import joint_interface as J
    R.memory_factory = lambda: J.joint_memory_factory
    R.context_sequence_factory = lambda: J.joint_context_sequence
    return J


def epoch_sampler(dataset, batch_size, seed):
    """Batches drawn without replacement within an epoch, reshuffled every epoch."""
    generator = torch.Generator().manual_seed(seed)
    order, cursor = torch.randperm(len(dataset), generator=generator), 0
    while True:
        ids = []
        while len(ids) < batch_size:
            take = min(batch_size - len(ids), len(order) - cursor)
            ids.extend(order[cursor:cursor + take].tolist())
            cursor += take
            if cursor == len(order):
                order, cursor = torch.randperm(len(dataset), generator=generator), 0
        items = [dataset[i] for i in ids]
        yield {key: torch.stack([item[key] for item in items]) for key in items[0]}


def sampled_mechanism(seed):
    """Moderate source-arm mechanism for one episode, deterministic in the episode seed."""
    ranges = SOURCE_DYNAMICS[ARGS.source_dynamics]
    if ranges is None:
        return R.SOURCE_MECH
    rng = np.random.default_rng([seed, 7919])
    return R.MechanismSpec(servo_gain=float(rng.uniform(*ranges["servo_gain"])),
                           delay_steps=int(rng.integers(ranges["delay_steps"][0], ranges["delay_steps"][1] + 1)),
                           payload_mass=float(rng.uniform(*ranges["payload_mass"])))


@contextmanager
def source_dynamics_for_collection():
    """Apply per-episode source mechanisms to teacher and DAgger collection only."""
    if SOURCE_DYNAMICS[ARGS.source_dynamics] is None:
        yield
        return
    from genedynamics.solvers.single.fada.learning import source_training
    original_instantiate = source_training.instantiate_task
    original_collect_teacher = R.collect_teacher

    def instantiate(task_name, *args, **kwargs):
        if kwargs.get("robot") == "panda" and "mechanism_spec" not in kwargs and "seed" in kwargs:
            kwargs["mechanism_spec"] = sampled_mechanism(kwargs["seed"])
        return original_instantiate(task_name, *args, **kwargs)

    def collect_teacher(task_seed, mode, output):
        saved = R.SOURCE_MECH
        R.SOURCE_MECH = sampled_mechanism(task_seed)
        try:
            return original_collect_teacher(task_seed, mode, output)
        finally:
            R.SOURCE_MECH = saved

    source_training.instantiate_task = instantiate
    R.collect_teacher = collect_teacher
    try:
        yield
    finally:
        source_training.instantiate_task = original_instantiate
        R.collect_teacher = original_collect_teacher


def build_native_trainer(rows):
    from genedynamics.envs.adapters.transfer_task import instantiate_task
    from genedynamics.solvers.single.fada.learning.native_task_training import NativeRoutedTaskPlannerIDMTrainer
    from genedynamics.solvers.single.fada.learning.task_training import released_model_config, source_statistics
    task = instantiate_task(R.TASK, robot="panda", history_len=R.HISTORY)
    cfg = released_model_config(rows[0].obs.shape[-1], history_len=R.HISTORY, pred_horizon=R.HORIZON,
                                cmd_dim=rows[0].current_command.shape[-1])
    if ARGS.interface == "joint_conditioned":
        if cfg["cmd_dim"] != 88:
            raise ValueError(f"joint-conditioned interface expects an 88-D command, got {cfg['cmd_dim']}")
        # Without this the IDM ignores the command, and therefore the joint features.
        cfg["idm_use_current_command_for_history"] = True
    trainer = NativeRoutedTaskPlannerIDMTrainer(cfg, source_statistics(rows, task=task), device=ARGS.device,
                                                planner_obs_loss_coef=ARGS.planner_obs_loss_coef)
    if ARGS.observation_chart != "task_v0":
        from genedynamics.learning.datasets.transfer.chart import chart_metadata
        trainer.observation_chart = chart_metadata(task.spec)
    return trainer


def native_updates(trainer, offline, real, shadows, updates, tag):
    from genedynamics.solvers.single.fada.learning.native_task_training import sample_native_source_batches
    started, curve = time.monotonic(), []
    real_data = real if real is not None and len(real) else None
    for update in range(1, updates + 1):
        bundle = sample_native_source_batches(offline, real_data, shadows, ARGS.batch_size)
        metrics = trainer.step(bundle)
        if not all(np.isfinite(v) for v in metrics.values()):
            raise RuntimeError(f"non-finite loss in {tag}")
        if update % 250 == 0 or update == updates:
            curve.append(dict(update=update, mode=bundle["mode"], **metrics))
            R.log(f"[{tag}] update {update}/{updates} ({bundle['mode']}) idm={metrics['idm_action_loss']:.4f} "
                  f"planner={metrics['planner_via_idm_action_loss']:.4f} ({time.monotonic() - started:.0f}s)")
    return curve


def load_state(path):
    return torch.load(path, weights_only=False, map_location="cpu")


# ------------------------------------------------------------- source stages ---
def teacher_fingerprint():
    return dict(base_fingerprint("teacher"), teacher_per_mode=ARGS.teacher_per_mode,
                teacher_val_per_mode=ARGS.teacher_val_per_mode, seeds=dict(teacher=R.SEEDS["teacher"],
                teacher_val=R.SEEDS["teacher_val"]), source_ranges=SOURCE_DYNAMICS[ARGS.source_dynamics])


def stage_teacher(root):
    out = root / "teacher"
    fingerprint = teacher_fingerprint()
    if guarded(out, fingerprint):
        return R.read_json(out / "summary.json")
    with source_dynamics_for_collection():
        summary = R.stage_teacher(root, ARGS)
    seal(out, fingerprint)
    return summary


def bc_fingerprint():
    return dict(base_fingerprint("bc"), upstream=teacher_fingerprint(), bc_updates=ARGS.bc_updates,
                batch_size=ARGS.batch_size, planner_obs_loss_coef=ARGS.planner_obs_loss_coef,
                trainer="NativeRoutedTaskPlannerIDMTrainer")


def stage_bc(root):
    from genedynamics.solvers.single.fada.learning.task_training import TaskWindowDataset
    out = root / "bc"
    fingerprint = bc_fingerprint()
    if guarded(out, fingerprint):
        return
    torch.manual_seed(ARGS.train_seed)
    np.random.seed(ARGS.train_seed)
    rows = R.load_teacher_rows(root, "train")
    trainer = build_native_trainer(rows)
    offline = TaskWindowDataset(rows, history_len=R.HISTORY, pred_horizon_k=R.HORIZON)
    curve = native_updates(trainer, offline, None, [], ARGS.bc_updates, "bc")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(trainer.get_training_state(), out / "training_state.pt")
    torch.save(R.with_decoder(trainer.checkpoint()), out / "checkpoint.pt")
    R.write_json(out / "summary.json", dict(windows=len(offline), episodes=len(rows), curve=curve))
    seal(out, fingerprint)


def dagger_fingerprint():
    return dict(base_fingerprint("dagger"), upstream=bc_fingerprint(), dagger_rounds=ARGS.dagger_rounds,
                dagger_anneal_rounds=ARGS.dagger_anneal_rounds, dagger_episodes_per_round=ARGS.dagger_episodes_per_round,
                dagger_updates=ARGS.dagger_updates, dagger_teacher_start=ARGS.dagger_teacher_start,
                select_episodes=ARGS.select_episodes, seeds=dict(dagger=R.SEEDS["dagger"], select=R.SEEDS["select"]))


def stage_dagger(root):
    from genedynamics.solvers.single.fada.learning.source_training import collect_full_dagger
    from genedynamics.solvers.single.fada.learning.task_training import TaskWindowDataset
    out = root / "dagger"
    fingerprint = dagger_fingerprint()
    final = out / f"round{ARGS.dagger_rounds}" / "checkpoint.pt"
    # A partial run is resumed only with an identical configuration; the fingerprint is
    # written before the first round so interrupted runs stay checkable.
    if not guarded(out, fingerprint):
        seal(out, fingerprint)
    if final.exists():
        return R.select_round(root, ARGS)
    rows = R.load_teacher_rows(root, "train")
    offline = TaskWindowDataset(rows, history_len=R.HISTORY, pred_horizon_k=R.HORIZON)
    trainer = build_native_trainer(rows)
    trainer.restore_training_state(load_state(root / "bc" / "training_state.pt"))
    torch.manual_seed(ARGS.train_seed + 1)
    shadows, real_rows = [], []
    anneal = min(ARGS.dagger_anneal_rounds, ARGS.dagger_rounds)
    beta = np.concatenate([np.linspace(ARGS.dagger_teacher_start, 0.0, anneal), np.zeros(ARGS.dagger_rounds - anneal)])
    use_memory = R.CONTEXT == "memory"
    for round_index in range(1, ARGS.dagger_rounds + 1):
        round_dir = out / f"round{round_index}"
        if (round_dir / "checkpoint.pt").exists():
            trainer.restore_training_state(load_state(round_dir / "training_state.pt"))
            shadows = load_state(round_dir / "shadows.pt")
            real_rows = load_state(round_dir / "real_rows.pt")
            continue
        checkpoint = trainer.checkpoint()  # continuous; collect_full_dagger attaches the decoder itself
        episodes = []
        with source_dynamics_for_collection():
            for index in range(ARGS.dagger_episodes_per_round):
                mode = index % 2
                seed = R.SEEDS["dagger"] + 1000 * round_index + index
                np.random.seed(seed)
                row, labels, report = collect_full_dagger(
                    R.TASK, checkpoint, seed=seed, mode=mode, teacher_probability=float(beta[round_index - 1]),
                    output=round_dir / "episodes" / f"mode{mode}_seed{seed}", device=ARGS.rollout_device,
                    guard=R.no_guard, teacher_factory=R.teacher_factory, student_decoder=R.ACTION_DECODER,
                    memory_factory=R.memory_factory() if use_memory else None,
                    context_sequence_factory=R.context_sequence_factory() if use_memory else None)
                shadows.extend(labels)
                real_rows.append(row)
                outcome = report["evaluation"]["outcomes"]
                episodes.append(dict(seed=seed, mode=mode, labels=len(labels), executed_controls=len(row.actions),
                                     mechanism=mech_dict(sampled_mechanism(seed)), outcomes=outcome))
                R.log(f"[dagger] round {round_index} beta={beta[round_index - 1]:.2f} mode{mode} seed{seed}: "
                      f"{len(labels)} shadow labels, {len(row.actions)} executed controls, {outcome}")
        real = TaskWindowDataset(real_rows, history_len=R.HISTORY, pred_horizon_k=R.HORIZON)
        curve = native_updates(trainer, offline, real, shadows, ARGS.dagger_updates, f"dagger r{round_index}")
        round_dir.mkdir(parents=True, exist_ok=True)
        torch.save(shadows, round_dir / "shadows.pt")
        torch.save(real_rows, round_dir / "real_rows.pt")
        torch.save(trainer.get_training_state(), round_dir / "training_state.pt")
        round_checkpoint = R.with_decoder(trainer.checkpoint())
        torch.save(round_checkpoint, round_dir / "checkpoint.pt")
        seeds, modes = R.eval_seeds(R.SEEDS["select"], ARGS.select_episodes)
        selection = R.rollout_policy(round_checkpoint, "panda", R.SOURCE_MECH, seeds, modes)
        R.log(f"[dagger] round {round_index} selection: {selection['successes']}/{ARGS.select_episodes} "
              f"{selection['outcomes']}")
        R.write_json(round_dir / "summary.json", dict(
            teacher_probability=float(beta[round_index - 1]), episodes=episodes,
            total_shadow_labels=len(shadows), executed_windows=len(real), curve=curve,
            selection_successes=int(selection["successes"]), selection_outcomes=selection["outcomes"]))
    return R.select_round(root, ARGS)


# ------------------------------------------------- release source recipe ---
def release_trainer(rows):
    """AugmentedNativeTrainer (release augmentation) on the active chart."""
    from genedynamics.envs.adapters.transfer_task import instantiate_task
    from genedynamics.solvers.single.fada.learning.task_training import released_model_config, source_statistics
    import release_source as RS
    task = instantiate_task(R.TASK, robot="panda", history_len=R.HISTORY)
    cfg = released_model_config(rows[0].obs.shape[-1], history_len=R.HISTORY, pred_horizon=R.HORIZON,
                                cmd_dim=rows[0].current_command.shape[-1])
    trainer = RS.AugmentedNativeTrainer(cfg, source_statistics(rows, task=task), spec=task.spec, device=ARGS.device,
                                        planner_obs_loss_coef=ARGS.planner_obs_loss_coef)
    if ARGS.observation_chart != "task_v0":
        from genedynamics.learning.datasets.transfer.chart import chart_metadata
        trainer.observation_chart = chart_metadata(task.spec)
    return trainer


def release_updates(trainer, offline, real, shadows, updates, tag, generator, suboptimal=(None,None)):
    import release_source as RS
    started, curve = time.monotonic(), []
    for update in range(1, updates + 1):
        bundle = RS.route_bundle(offline, real, shadows, ARGS.source_batch_size, generator=generator,
                                 suboptimal=suboptimal[0], suboptimal_shadows=suboptimal[1])
        metrics = trainer.step(bundle)
        if not all(np.isfinite(v) for v in metrics.values()):
            raise RuntimeError(f"non-finite loss in {tag}")
        if update % 250 == 0 or update == updates:
            curve.append(dict(update=update, mode=bundle["mode"], **metrics))
            R.log(f"[{tag}] update {update}/{updates} ({bundle['mode']}) idm={metrics['idm_action_loss']:.4f} "
                  f"planner={metrics['planner_via_idm_action_loss']:.4f} ({time.monotonic() - started:.0f}s)")
    return curve


def warmup_fingerprint():
    import release_source as RS
    return dict(base_fingerprint("warmup"), upstream=teacher_fingerprint(), recipe="release",
                warmup_updates=ARGS.warmup_updates, batch_size=ARGS.source_batch_size,
                val_ratio=ARGS.val_ratio, planner_obs_loss_coef=ARGS.planner_obs_loss_coef,
                augmentation=RS.AUGMENTATION, trainer="AugmentedNativeTrainer")


def teacher_groups(root):
    """Successful, mode-matched teacher episodes split by episode into train / validation."""
    import release_source as RS
    rows = R.load_teacher_rows(root, "train")
    train, val, _ = RS.split_groups(list(range(len(rows))), keep_ratio=1.0, val_ratio=ARGS.val_ratio,
                                    seed=ARGS.train_seed + 11)
    return [rows[i] for i in train], [rows[i] for i in val]


def stage_warmup(root):
    import release_source as RS
    from vector_windows import VectorWindows
    out = root / "warmup"
    fingerprint = warmup_fingerprint()
    if guarded(out, fingerprint):
        return
    torch.manual_seed(ARGS.train_seed)
    np.random.seed(ARGS.train_seed)
    train_rows, val_rows = teacher_groups(root)
    trainer = release_trainer(train_rows)
    offline = VectorWindows(train_rows, history_len=R.HISTORY, pred_horizon_k=R.HORIZON)
    generator = torch.Generator().manual_seed(ARGS.train_seed + 3)
    import ppo_integration
    suboptimal = ppo_integration.load_suboptimal(sys.modules[__name__], root)
    curve = release_updates(trainer, offline, None, None, ARGS.warmup_updates, "warmup", generator, suboptimal)
    val = VectorWindows(val_rows, history_len=R.HISTORY, pred_horizon_k=R.HORIZON) if val_rows else None
    out.mkdir(parents=True, exist_ok=True)
    torch.save(trainer.get_training_state(), out / "training_state.pt")
    torch.save(R.with_decoder(trainer.checkpoint()), out / "checkpoint.pt")
    R.write_json(out / "summary.json", dict(
        teacher_train_episodes=len(train_rows), teacher_val_episodes=len(val_rows),
        teacher_train_controls=int(sum(len(r.actions) for r in train_rows)),
        teacher_val_controls=int(sum(len(r.actions) for r in val_rows)), windows=len(offline),
        updates=ARGS.warmup_updates, samples=ARGS.warmup_updates * ARGS.source_batch_size, curve=curve,
        teacher_val_metrics=RS.action_metrics(trainer, val, 2048, ARGS.train_seed + 5)))
    seal(out, fingerprint)
    # Model selection and held-out reporting read dagger/round<k>; the warmup model is round 0.
    R.log(f"[warmup] {len(train_rows)} train / {len(val_rows)} val teacher episodes, {len(offline)} windows")


def release_dagger_fingerprint():
    import release_source as RS
    return dict(base_fingerprint("dagger"), upstream=warmup_fingerprint(), recipe="release",
                iterations=ARGS.dagger_rounds, logical_envs=ARGS.logical_envs, rollout_steps=ARGS.rollout_steps,
                updates_per_iteration=ARGS.dagger_updates, batch_size=ARGS.source_batch_size,
                keep_ratio=ARGS.keep_ratio, val_ratio=ARGS.val_ratio, sigma=ARGS.exploration_sigma,
                sigma_space="normalized action half-range, Gaussian", shadow="every control step",
                teacher_mixing=None, select_episodes=ARGS.select_episodes, augmentation=RS.AUGMENTATION,
                seeds=dict(dagger=R.SEEDS["release_dagger"], seeds_per_job=ARGS.rollout_steps,
                           select=R.SEEDS["select"]), completion_marker="complete.json")


def worker_setup():
    return dict(native_dir=str(HERE), task=ARGS.task, observation_chart=ARGS.observation_chart,
                args=dict(source_dynamics=ARGS.source_dynamics, interface=ARGS.interface,
                          task=ARGS.task, source_recipe=ARGS.source_recipe,
                          teacher_kind=getattr(ARGS, "teacher_kind", "scripted"),
                          oracle_checkpoint=getattr(ARGS, "oracle_checkpoint", None)),
                seeds=dict(R.SEEDS), action_decoder=R.ACTION_DECODER)


def stage_release_dagger(root):
    """Release DAgger: student-only rollouts with exploration noise, per-step shadow labels."""
    import release_source as RS
    from vector_windows import VectorLabels, VectorWindows
    out = root / "dagger"
    fingerprint = release_dagger_fingerprint()
    if not guarded(out, fingerprint):
        seal(out, fingerprint)
    # A round counts as done only when complete.json exists; it is written after every other
    # file of the round, so an interrupted round is discarded and collected again.
    if (out / f"round{ARGS.dagger_rounds}" / "complete.json").exists():
        return R.select_round(root, ARGS)
    train_rows, val_rows = teacher_groups(root)
    offline = VectorWindows(train_rows, history_len=R.HISTORY, pred_horizon_k=R.HORIZON)
    teacher_val = VectorWindows(val_rows, history_len=R.HISTORY, pred_horizon_k=R.HORIZON) if val_rows else None
    trainer = release_trainer(train_rows)
    trainer.restore_training_state(load_state(root / "warmup" / "training_state.pt"))
    generator = torch.Generator().manual_seed(ARGS.train_seed + 7)
    real_train, shadow_train, real_val = [], [], []
    import ppo_integration
    suboptimal = ppo_integration.load_suboptimal(sys.modules[__name__], root)
    for iteration in range(1, ARGS.dagger_rounds + 1):
        round_dir = out / f"round{iteration}"
        if (round_dir / "complete.json").exists():
            data = load_state(round_dir / "groups.pt")
            real_train += [g["trajectory"] for g in data["train"]]
            shadow_train += [label for g in data["train"] for label in g["labels"]]
            real_val += [g["trajectory"] for g in data["val"]]
            trainer.restore_training_state(load_state(round_dir / "training_state.pt"))
            generator.set_state(data["generator_state"])
            continue
        if round_dir.exists():
            R.log(f"[dagger] iteration {iteration} was interrupted; discarding its partial files")
            shutil.rmtree(round_dir)
        round_dir.mkdir(parents=True)
        current = round_dir / "collection_policy.pt"
        torch.save(trainer.checkpoint(), current)  # continuous; the collector attaches the decoder
        jobs = [dict(checkpoint_path=str(current), env_index=env, steps=ARGS.rollout_steps,
                     seed_base=release_job_seed_base(iteration, env), seed_block=ARGS.rollout_steps,
                     noise_seed=ARGS.train_seed * 1000003 + 1009 * iteration + env, sigma=ARGS.exploration_sigma)
                for env in range(ARGS.logical_envs)]
        with source_dynamics_for_collection():
            results, wall = RS.run_jobs(jobs, worker_setup(), ARGS.workers)
        groups = [g for result in results for g in result["groups"]]
        totals = {key: int(sum(r["counts"][key] for r in results)) for key in results[0]["counts"]}
        train, val, dropped = RS.split_groups(groups, keep_ratio=ARGS.keep_ratio, val_ratio=ARGS.val_ratio,
                                              seed=ARGS.train_seed * 31 + iteration)
        real_train += [g["trajectory"] for g in train]
        shadow_train += [label for g in train for label in g["labels"]]
        real_val += [g["trajectory"] for g in val]
        real = VectorWindows(real_train, history_len=R.HISTORY, pred_horizon_k=R.HORIZON)
        shadows = VectorLabels(shadow_train)
        curve = release_updates(trainer, offline, real, shadows, ARGS.dagger_updates, f"dagger r{iteration}", generator, suboptimal)
        round_checkpoint = R.with_decoder(trainer.checkpoint())
        torch.save(round_checkpoint, round_dir / "checkpoint.pt")
        torch.save(trainer.get_training_state(), round_dir / "training_state.pt")
        torch.save(dict(train=train, val=val, generator_state=generator.get_state()), round_dir / "groups.pt")
        current.unlink()
        seeds, modes = R.eval_seeds(R.SEEDS["select"], ARGS.select_episodes)
        selection = R.rollout_policy(round_checkpoint, "panda", R.SOURCE_MECH, seeds, modes)
        executed_val = VectorWindows(real_val, history_len=R.HISTORY, pred_horizon_k=R.HORIZON) if real_val else None
        summary = dict(
            collection=dict(wall_s=round(wall, 1), workers=ARGS.workers, logical_envs=ARGS.logical_envs, **totals,
                            groups=len(groups), kept_train=len(train), kept_val=len(val), dropped=len(dropped),
                            outcomes={o: sum(g["outcome"] == o for g in groups) for o in {g["outcome"] for g in groups}}),
            buffers=dict(executed_train_trajectories=len(real_train), executed_train_windows=len(real),
                         shadow_train_labels=len(shadows), executed_val_trajectories=len(real_val)),
            updates=ARGS.dagger_updates, samples=ARGS.dagger_updates * ARGS.source_batch_size, curve=curve,
            validation=dict(teacher=RS.action_metrics(trainer, teacher_val, 2048, ARGS.train_seed + iteration),
                            executed=RS.action_metrics(trainer, executed_val, 2048, ARGS.train_seed + 7 * iteration)),
            selection_successes=int(selection["successes"]), selection_outcomes=selection["outcomes"])
        R.write_json(round_dir / "summary.json", summary)
        R.write_json(round_dir / "complete.json", dict(iteration=iteration, files=sorted(
            p.name for p in round_dir.iterdir()), time=time.strftime("%Y-%m-%d %H:%M:%S")))  # written last
        R.log(f"[dagger] iteration {iteration}: {totals['student_controls']} student controls, "
              f"{totals['labels']} shadow labels ({totals['dropped_labels']} incomplete dropped), "
              f"kept {len(train)}+{len(val)} / {len(groups)} episodes, collection {wall:.0f}s; "
              f"selection {selection['successes']}/{ARGS.select_episodes} {selection['outcomes']}")
    return R.select_round(root, ARGS)


def heldout_fingerprint():
    upstream = release_dagger_fingerprint() if ARGS.source_recipe == "release" else dagger_fingerprint()
    return dict(base_fingerprint("heldout"), upstream=upstream, rerank_top=ARGS.rerank_top,
                rerank_episodes=ARGS.rerank_episodes, heldout_episodes=ARGS.heldout_episodes,
                heldout_also=list(ARGS.heldout_also), seeds=dict(rerank=R.SEEDS["rerank"], heldout=R.SEEDS["heldout"]))


def stage_heldout(root):
    out = root / "heldout"
    fingerprint = heldout_fingerprint()
    if guarded(out, fingerprint):
        return R.read_json(out / "summary.json")
    summary = R.stage_heldout(root, ARGS)
    seal(out, fingerprint)
    return summary


def stage_validate(root, checkpoint_path):
    """Execution-module checks of the chosen source checkpoint, plus a same-arm dynamics check."""
    from genedynamics.solvers.single.fada.learning.task_training import TaskWindowDataset
    out = root / "validate"
    fingerprint = dict(base_fingerprint("validate"), checkpoint_sha256=file_sha(checkpoint_path),
                       validate_episodes=ARGS.validate_episodes,
                       seeds=dict(source_dev=R.SEEDS["select"] + SOURCE_DEV_OFFSET),
                       shifted=mech_dict(R.TARGET_MECHS["shifted"]))
    if guarded(out, fingerprint):
        return R.read_json(out / "summary.json")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    rows = R.load_teacher_rows(root, "train")
    trainer = build_native_trainer(rows)
    trainer.model.load_state_dict(checkpoint["model_state_dict"])
    trainer.model.eval()

    def action_errors(dataset, count, seed):
        generator = torch.Generator().manual_seed(seed)
        ids = torch.randperm(len(dataset), generator=generator)[:count].tolist()
        items = [dataset[i] for i in ids]
        batch = trainer.normalize({key: torch.stack([item[key] for item in items]) for key in items[0]})
        inputs = (batch["history_obs"], batch["history_act"], batch["current_command"])
        with torch.no_grad():
            with_true = trainer.model(*inputs, history_valid_mask=batch["history_valid_mask"],
                                      future_obs_override=batch["future_observations"])[:, 0]
            with_plan = trainer.model(*inputs, history_valid_mask=batch["history_valid_mask"])[:, 0]
        target = batch["target_actions"][:, 0]
        return dict(windows=len(ids),
                    idm_true_future_mse=float(((with_true - target) ** 2).mean()),
                    deployed_planner_future_mse=float(((with_plan - target) ** 2).mean()),
                    planner_vs_true_future_action_gap=float(((with_plan - with_true) ** 2).mean()),
                    units="normalized action space, first executed action")

    summary = {}
    val_rows = R.load_teacher_rows(root, "val")
    if val_rows:
        summary["teacher_val"] = action_errors(TaskWindowDataset(val_rows, history_len=R.HISTORY,
                                                                 pred_horizon_k=R.HORIZON), 2048, ARGS.train_seed)
    last = root / "dagger" / f"round{ARGS.dagger_rounds}" / "real_rows.pt"
    if last.exists():
        summary["executed_dagger_trajectories"] = action_errors(
            TaskWindowDataset(load_state(last), history_len=R.HISTORY, pred_horizon_k=R.HORIZON), 2048,
            ARGS.train_seed + 1)
    val_groups = [g for r in range(1, ARGS.dagger_rounds + 1)
                  for g in (load_state(root / "dagger" / f"round{r}" / "groups.pt")["val"]
                            if (root / "dagger" / f"round{r}" / "groups.pt").exists() else [])]
    if val_groups:
        summary["executed_dagger_validation_episodes"] = action_errors(
            TaskWindowDataset([g["trajectory"] for g in val_groups], history_len=R.HISTORY,
                              pred_horizon_k=R.HORIZON), 2048, ARGS.train_seed + 1)
    seeds, modes = R.eval_seeds(R.SEEDS["select"] + SOURCE_DEV_OFFSET, ARGS.validate_episodes)
    for name, mechanism in (("source", R.SOURCE_MECH), ("source_arm_shifted", R.TARGET_MECHS["shifted"])):
        result = R.rollout_policy(checkpoint, "panda", mechanism, seeds, modes)
        summary[f"closed_loop_panda_{name}"] = dict(successes=int(result["successes"]), requested=len(seeds),
                                                    mechanism=mech_dict(mechanism), outcomes=result["outcomes"],
                                                    per_mode=R.per_mode(result))
    for key, value in summary.items():
        R.log(f"[validate] {key}: {value}")
    R.write_json(out / "summary.json", summary)
    seal(out, fingerprint)
    return summary


# ------------------------------------------------------------- target stages ---
def preparation_bound(task):
    """Upper bound of the scripted reset preparation, in charged control steps.

    Go2+Z1 runs up to 50 stance transitions inside every reset (task manifest
    `reset_preparation_control_steps`); the other robots prepare without controls.
    """
    manifest = getattr(getattr(task._provider, "scene", None), "manifest", None) or {}
    return int(manifest.get("reset_preparation_control_steps", 0))


def may_start_episode(used, bound, controls):
    """Budget rule shared by collection and nested prefixes: a reset starts only when its
    whole preparation and at least one policy control still fit in the budget."""
    return used + bound + 1 <= controls


def collect_mode_records(task, checkpoint, *, mode, seconds, seed):
    """Reward-free target rollouts of the frozen source student in one mode.

    The budget is a hard cap on charged control steps, reset preparation included:
    a new episode starts only when `may_start_episode` allows it, and the remainder
    is reported as unused. Every episode (failed ones included) is kept. Returns
    trajectories, per-episode charges in collection order and an accounting dict
    checked against the task's own lifetime counters.
    """
    from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy
    from genedynamics.solvers.single.fada.learning.task_training import (
        TaskTrajectory, portable_history, portable_observation)
    target = int(np.ceil(seconds / task.config.control_dt))
    bound = preparation_bound(task)
    if not may_start_episode(0, bound, target):
        raise ValueError(f"budget of {target} controls cannot hold one reset preparation ({bound}) and one control")
    policy = SourceTaskPolicy.from_checkpoint(checkpoint, task=task, device=ARGS.rollout_device,
                                              memory_factory=R.memory_factory())
    before = dict(task.lifetime_accounting)
    records, charges = [], []

    def start(episode_seed):
        prep_before = task.lifetime_accounting.get("preparation_control_steps", 0)
        task.reset((episode_seed,), seed=episode_seed)
        task.set_modes(mode)
        policy.reset()
        prepared = task.lifetime_accounting.get("preparation_control_steps", 0) - prep_before
        if prepared > bound:
            raise RuntimeError(f"reset preparation used {prepared} controls, above the declared bound {bound}")
        return [task.observe()], [], prepared

    generation, charged = 0, 0
    while may_start_episode(charged, bound, target):
        public_rows, actions, preparation = start(seed + generation)
        charged += preparation
        done = bool(task.state.status[0] != 0)  # a failed preparation ends the episode before any control
        while charged < target and not done:
            action = policy.act(portable_history(task))[0]
            result = task.step(action)
            actions.append(action.copy())
            public_rows.append(result.observation)
            charged += 1
            done = bool(result.done[0])
        if actions:
            obs = np.concatenate([portable_observation(row, spec=task.spec) for row in public_rows])
            previous = np.concatenate([row["previous_action"] for row in public_rows])
            command = np.concatenate([np.concatenate((row["goal_position"], row["goal_rotation"].reshape(1, 9),
                                                      np.eye(2, dtype=np.float32)[mode][None]), axis=-1)
                                      for row in public_rows])
            row = TaskTrajectory(obs, np.asarray(actions), command, previous, "unrewarded_target_B_log")
            records.append(R.with_context(row, public_rows, mode, task.spec))
        else:
            records.append(None)  # preparation ended the episode before any control; still charged
        charges.append(dict(seed=seed + generation, mode=mode, preparation_controls=int(preparation),
                            controls=len(actions), done=done))
        generation += 1
    after = dict(task.lifetime_accounting)
    actual = {key: int(after.get(key, 0) - before.get(key, 0)) for key in ("preparation_control_steps", "control_steps")}
    recorded = dict(preparation_control_steps=sum(c["preparation_controls"] for c in charges),
                    control_steps=sum(c["controls"] for c in charges))
    if actual != recorded or sum(actual.values()) != charged or charged > target:
        raise RuntimeError(f"budget accounting mismatch: task {actual}, recorded {recorded}, "
                           f"charged {charged}, budget {target}")
    accounting = dict(budget_controls=target, charged_controls=charged, unused_controls=target - charged,
                      preparation_bound=bound, episodes=len(charges), **{f"task_{k}": v for k, v in actual.items()},
                      task_lifetime=after)
    return records, charges, accounting


def nested_prefix(records, charges, controls, bound):
    """What a collection with a budget of `controls` would have kept, cut from a longer one.

    Applies the collection rule (`may_start_episode`) to the recorded stream: whole
    preparations are charged, the episode in progress at the cutoff is truncated, and
    the remainder is unused. Returns (trajectories, charge dict); charged + unused == controls.
    """
    kept, used, prep, data, started = [], 0, 0, 0, 0
    for row, charge in zip(records, charges):
        if not may_start_episode(used, bound, controls):
            break
        started += 1
        used += charge["preparation_controls"]
        prep += charge["preparation_controls"]
        take = min(charge["controls"], controls - used)
        if row is not None and take > 0:
            if take < len(row.actions):
                extra = len(row.obs) - len(row.actions)  # obs/command/previous carry the final frame
                row = replace(row, obs=row.obs[:take + extra], actions=row.actions[:take],
                              current_command=row.current_command[:take + extra],
                              previous_issued=row.previous_issued[:take + extra])
            kept.append(row)
        used += take
        data += take
    if used > controls:
        raise RuntimeError(f"nested prefix charged {used} of {controls}")
    return kept, dict(trajectories=len(kept), episodes_started=started, charged_controls=used,
                      preparation_controls=prep, policy_controls=data, unused_controls=controls - used,
                      budget_controls=controls)


def logs_fingerprint(checkpoint_path):
    return dict(base_fingerprint("logs"), checkpoint_sha256=file_sha(checkpoint_path), budgets=list(R.BUDGETS),
                target_robot=R.TARGET_ROBOT, mechanisms={k: mech_dict(v) for k, v in R.TARGET_MECHS.items()},
                seeds=dict(logs=R.SEEDS["logs"]), budget_split="even per mode, nested prefixes, preparation charged",
                budget_rule="hard cap: a reset starts only if its preparation bound and one control fit; v2")


def stage_logs(root, checkpoint_path):
    from genedynamics.envs.adapters.transfer_task import instantiate_task
    out = root / "logs"
    fingerprint = logs_fingerprint(checkpoint_path)
    if guarded(out, fingerprint):
        return R.read_json(out / "summary.json")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    summary = {}
    per_mode_max = max(R.BUDGETS) / 2.0
    for mech_index, (mech_name, mechanism) in enumerate(R.TARGET_MECHS.items()):
        collections = {}
        for mode in (0, 1):
            seed = R.SEEDS["logs"] + 10000 * mech_index + 5000 * mode
            task = instantiate_task(R.TASK, robot=R.TARGET_ROBOT, mechanism_spec=mechanism, seed=seed,
                                    history_len=R.HISTORY)
            records, charges, accounting = collect_mode_records(task, checkpoint, mode=mode,
                                                                seconds=per_mode_max, seed=seed)
            collections[mode] = (records, charges, task.config.control_dt, accounting)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({mode: c[:2] for mode, c in collections.items()}, out / f"{mech_name}_collection.pt")
        per_budget = {}
        for budget in R.BUDGETS:
            nested, counts = [], {}
            for mode, (records, charges, dt, accounting) in collections.items():
                controls = int(np.ceil(budget / 2.0 / dt))
                kept, counts[f"mode_{mode}"] = nested_prefix(records, charges, controls, accounting["preparation_bound"])
                nested.extend(kept)
            torch.save(nested, out / f"{mech_name}_{budget}s.pt")
            per_budget[f"{budget}s"] = counts
            R.log(f"[logs] {R.TARGET_ROBOT} {mech_name} nested {budget}s: {counts}")
        summary[mech_name] = dict(budgets=per_budget, collection={
            f"mode_{mode}": dict(episodes=c[1], accounting=c[3]) for mode, c in collections.items()})
    R.write_json(out / "summary.json", summary)
    seal(out, fingerprint)
    return summary


def adapt_settings():
    preset = dict(ADAPT_PRESETS[ARGS.adapt_preset])
    for key in ("steps", "learning_rate", "batch_size"):
        override = getattr(ARGS, f"adapt_{key}")
        if override is not None:
            preset[key] = override
    return preset


def stage_adapt(root, checkpoint_path):
    from genedynamics.solvers.single.fada.learning.task_training import TaskWindowDataset
    from genedynamics.solvers.single.fada.learning.trainer import FADAIDMAdapter, IDMAdaptationConfig
    settings = adapt_settings()
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    logs_fp = json.loads((root / "logs" / "fingerprint.json").read_text())
    for mech_name in R.TARGET_MECHS:
        for budget in R.BUDGETS:
            data_path = root / "logs" / f"{mech_name}_{budget}s.pt"
            records = torch.load(data_path, weights_only=False)
            data = TaskWindowDataset(records, history_len=R.HISTORY, pred_horizon_k=R.HORIZON)
            for method in ARGS.adapt_methods:
                target = root / "adapt" / f"{mech_name}_{budget}s_{method}"
                fingerprint = dict(base_fingerprint("adapt"), checkpoint_sha256=file_sha(checkpoint_path),
                                   logs=logs_fp, data_sha256=file_sha(data_path), method=method,
                                   preset=ARGS.adapt_preset, settings=settings)
                if guarded(target, fingerprint):
                    continue
                torch.manual_seed(ARGS.train_seed)
                config = IDMAdaptationConfig(finetune_method=method, learning_rate=settings["learning_rate"],
                                             weight_decay=settings["weight_decay"], grad_clip=settings["grad_clip"])
                adapter = FADAIDMAdapter(checkpoint, device=ARGS.device, config=config)
                planner_before = {k: v.detach().clone() for k, v in adapter.model.planner.state_dict().items()}
                sampler = epoch_sampler(data, settings["batch_size"], ARGS.train_seed)
                started, curve = time.monotonic(), []
                for update in range(1, settings["steps"] + 1):
                    metrics = adapter.step(next(sampler))
                    if update % 50 == 0 or update == settings["steps"]:
                        curve.append(dict(update=update, **{k: float(v) for k, v in metrics.items()}))
                planner_frozen = all(torch.equal(planner_before[k], v)
                                     for k, v in adapter.model.planner.state_dict().items())
                target.mkdir(parents=True, exist_ok=True)
                torch.save(adapter.export_checkpoint(), target / "checkpoint.pt")
                summary = dict(windows=len(data), method=method, preset=ARGS.adapt_preset, settings=settings,
                               lora=dict(rank=config.rank, alpha=config.alpha, dropout=config.dropout,
                                         target_scope=config.target_scope, horizon_gamma=config.horizon_gamma),
                               planner_frozen=planner_frozen, wall_s=round(time.monotonic() - started, 1), curve=curve)
                R.write_json(target / "summary.json", summary)
                seal(target, fingerprint)
                R.log(f"[adapt] {target.name}: {len(data)} windows, {settings['steps']}x{settings['batch_size']} "
                      f"lr={settings['learning_rate']}, planner_frozen={planner_frozen}, {summary['wall_s']}s, "
                      f"last loss={curve[-1].get('loss')}")


def stage_evaluate(root, checkpoint_path):
    split = ARGS.eval_split
    base = ARGS.test_seed_base if split == "test" else DEV_SEED_BASE
    seeds, modes = R.eval_seeds(base, ARGS.eval_episodes)
    out = root / f"evaluate_{split}{ARGS.eval_tag}"
    adapted = {f"{m}_{b}s_{method}": root / "adapt" / f"{m}_{b}s_{method}" / "checkpoint.pt"
               for m in R.TARGET_MECHS for b in R.BUDGETS for method in ARGS.adapt_methods}
    fingerprint = dict(base_fingerprint("evaluate"), split=split, seeds=seeds, modes=modes,
                       target_robot=R.TARGET_ROBOT, mechanisms={k: mech_dict(v) for k, v in R.TARGET_MECHS.items()},
                       source_sha256=file_sha(checkpoint_path),
                       adapted_sha256={k: file_sha(v) for k, v in adapted.items()})
    if guarded(out, fingerprint):
        return R.read_json(out / "summary.json")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    table = {}
    for mech_name, mechanism in R.TARGET_MECHS.items():
        rows = {
            "teacher (scripted, no adaptation)": R.rollout_scripted("teacher", R.TARGET_ROBOT, mechanism, seeds, modes),
            R.REFERENCE_NAME: R.rollout_scripted("feedback", R.TARGET_ROBOT, mechanism, seeds, modes),
            "FADA source student, 0 s": R.rollout_policy(checkpoint, R.TARGET_ROBOT, mechanism, seeds, modes),
        }
        for budget in R.BUDGETS:
            for method in ARGS.adapt_methods:
                path = adapted[f"{mech_name}_{budget}s_{method}"]
                rows[f"FADA {method}, {budget} s"] = R.rollout_policy(torch.load(path, weights_only=False),
                                                                      R.TARGET_ROBOT, mechanism, seeds, modes)
        for name, row in rows.items():
            R.log(f"[evaluate] {split} {R.TARGET_ROBOT} {mech_name:8s} {name:36s} "
                  f"{row['successes']}/{row['requested_episodes']} {row['outcomes']} {R.per_mode(row)}")
        table[mech_name] = {name: dict(successes=row["successes"], requested=row["requested_episodes"],
                                       outcomes=row["outcomes"], per_mode=R.per_mode(row)) for name, row in rows.items()}
    R.write_json(out / "summary.json", dict(split=split, seeds=seeds, modes=modes, table=table))
    seal(out, fingerprint)
    return table


# ------------------------------------------------------------------- main ---
DEV_SEED_BASE = None


def main():
    global R, ARGS, DEV_SEED_BASE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("t1", "t2", "t3", "t4"), default="t1")
    parser.add_argument("--run", default="r1")
    parser.add_argument("--instance", type=int, default=0)
    parser.add_argument("--stages", default="all",
                        help="comma list of teacher,bc,dagger,heldout,validate,logs,adapt,evaluate or 'all'")
    parser.add_argument("--seed", type=int, default=7, help="base training RNG seed (instance k uses seed + 1009 k)")
    parser.add_argument("--device", default="cpu", help="training and adaptation device, e.g. cpu or cuda")
    parser.add_argument("--rollout-device", default="cpu", help="device for policy inference inside simulation")
    parser.add_argument("--source-dynamics", choices=tuple(SOURCE_DYNAMICS), default="moderate")
    parser.add_argument("--observation-chart", choices=("task_v0", "task_joint_v1"), default="task_joint_v1",
                        help="task_joint_v1 (main, SPEC_task_joint_v1.md): history and future include normalized "
                             "arm joints; task_v0: the original 35-D task-space chart")
    parser.add_argument("--interface", choices=("task_space", "joint_conditioned"), default="task_space",
                        help="joint_conditioned appends 7 angles + 7 velocities + 7 mask bits to the command "
                             "and lets the IDM read the command (interface variant)")
    parser.add_argument("--teacher-kind", choices=("scripted", "ppo"), default="scripted")
    parser.add_argument("--oracle-checkpoint")
    parser.add_argument("--suboptimal-checkpoints", type=int, default=20)
    parser.add_argument("--suboptimal-ratio", type=float, default=1.0)
    parser.add_argument("--oracle-smoke", action="store_true", help="unqualified oracle collection only; <=4096 controls")
    parser.add_argument("--teacher-per-mode", type=int, default=12)
    parser.add_argument("--teacher-val-per-mode", type=int, default=2)
    parser.add_argument("--bc-updates", type=int, default=3000)
    parser.add_argument("--dagger-rounds", type=int, default=24)
    parser.add_argument("--dagger-anneal-rounds", type=int, default=12)
    parser.add_argument("--dagger-episodes-per-round", type=int, default=8)
    parser.add_argument("--dagger-updates", type=int, default=2000)
    parser.add_argument("--dagger-teacher-start", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--planner-obs-loss-coef", type=float, default=0.0)
    parser.add_argument("--source-recipe", choices=("release", "local"), default="release",
                        help="release (SPEC_task_joint_v1 Section 2): warmup + student-only DAgger with per-step "
                             "shadow labels; local: the earlier annealed-teacher recipe")
    parser.add_argument("--logical-envs", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="collection processes (0 or 1: in-process)")
    parser.add_argument("--rollout-steps", type=int, default=500, help="control steps per logical env per iteration")
    parser.add_argument("--dagger-iters", type=int, default=30)
    parser.add_argument("--warmup-episodes", type=int, default=5, help="teacher episodes per logical env")
    parser.add_argument("--warmup-updates", type=int, default=2000)
    parser.add_argument("--iter-updates", type=int, default=1000)
    parser.add_argument("--source-batch-size", type=int, default=4096)
    parser.add_argument("--keep-ratio", type=float, default=0.5)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--exploration-sigma", type=float, default=0.05)
    parser.add_argument("--select-episodes", type=int, default=8)
    parser.add_argument("--rerank-top", type=int, default=3)
    parser.add_argument("--rerank-episodes", type=int, default=16)
    parser.add_argument("--heldout-episodes", type=int, default=32)
    parser.add_argument("--heldout-also", type=int, nargs="*", default=[12])
    parser.add_argument("--validate-episodes", type=int, default=16)
    parser.add_argument("--adapt-methods", nargs="+", default=["lora", "full"])
    parser.add_argument("--adapt-preset", choices=tuple(ADAPT_PRESETS), default="paper")
    parser.add_argument("--adapt-steps", type=int, default=None, help="override the preset")
    parser.add_argument("--adapt-learning-rate", type=float, default=None, help="override the preset")
    parser.add_argument("--adapt-batch-size", type=int, default=None, help="override the preset")
    parser.add_argument("--eval-split", choices=("test", "dev"), default="dev")
    parser.add_argument("--test-seed-base", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--eval-tag", default="")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    import ppo_integration
    if args.teacher_kind == "ppo":
        if not args.oracle_checkpoint or args.suboptimal_ratio <= 0 or args.suboptimal_checkpoints < 1:
            parser.error("PPO needs --oracle-checkpoint and positive suboptimal budget")
        args.oracle_checkpoint = str(Path(args.oracle_checkpoint).resolve())
        if args.oracle_smoke and (args.stages not in {"teacher", "suboptimal", "teacher,suboptimal"}
                or args.logical_envs * args.rollout_steps > 4096 or args.logical_envs*args.warmup_episodes>4):
            parser.error("oracle-smoke is bounded collection only; cannot produce a formal baseline")
    elif args.oracle_checkpoint or args.oracle_smoke:
        parser.error("oracle arguments require --teacher-kind ppo")
    args.oracle_identity = ppo_integration.identity(args)

    from genedynamics.learning.datasets.transfer.chart import set_observation_chart
    if args.interface == "joint_conditioned" and args.observation_chart != "task_v0":
        raise SystemExit("the command-channel joint variant (--interface joint_conditioned) uses the task_v0 chart")
    set_observation_chart(args.observation_chart)
    R = load_base(args.task)
    ARGS = args
    ppo_integration.install(sys.modules[__name__])
    torch.set_num_threads(args.threads)
    R.CONTEXT, R.MEMORY = "memory", "generic"
    R.PLANNER_OBS_LOSS_COEF = args.planner_obs_loss_coef
    joint_module = install_interface()
    args.train_seed = args.seed + TRAIN_SEED_STRIDE * args.instance
    if args.source_recipe == "release":
        # Warmup teacher data: warmup_episodes x logical_envs episodes, split by episode inside the pipeline.
        args.teacher_per_mode = args.warmup_episodes * args.logical_envs // 2
        args.teacher_val_per_mode = 0
        args.dagger_rounds = args.dagger_iters
        args.dagger_updates = args.iter_updates
    args.test_seed_base = args.test_seed_base if args.test_seed_base is not None else TEST_SEED_BASE[args.task]
    DEV_SEED_BASE = R.SEEDS["target_eval"]  # shared by all instances, used for configuration choices
    R.SEEDS = dict(R.SEEDS, release_dagger=R.SEEDS["teacher"] + RELEASE_DAGGER_OFFSET)
    R.SEEDS = {key: value + args.instance * INSTANCE_STRIDE for key, value in R.SEEDS.items()}
    plan = seed_plan()
    check_seed_plan(plan)
    root = Path("results/_local/fada_native") / args.task / args.run / f"inst{args.instance}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "invocations.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), argv=sys.argv[1:], args=vars(args),
                                     seeds=R.SEEDS, dev_seed_base=DEV_SEED_BASE, seed_plan=plan),
                                default=str) + "\n")
    if joint_module is not None:
        from genedynamics.envs.adapters.transfer_task import instantiate_task
        R.write_json(root / "interface.json", {
            robot: joint_module.describe(instantiate_task(R.TASK, robot=robot, history_len=R.HISTORY).spec)
            for robot in ("panda", R.TARGET_ROBOT)})
    wanted = {"teacher", "warmup", "bc", "dagger", "heldout", "validate", "logs", "adapt", "evaluate"} \
        if args.stages == "all" else set(args.stages.split(","))
    R.log(f"task={args.task} run={args.run} instance={args.instance} train_seed={args.train_seed} "
          f"recipe={args.source_recipe} chart={args.observation_chart} interface={args.interface} "
          f"device={args.device} source_dynamics={args.source_dynamics} adapt_preset={args.adapt_preset} "
          f"stages={sorted(wanted)} output={root}")

    if "teacher" in wanted:
        summary = stage_teacher(root)
        R.log(f"[teacher] train success rate {summary['train_success']:.2f}")
    if "suboptimal" in wanted:
        ppo_integration.suboptimal_stage(sys.modules[__name__], root)
    if R.ACTION_DECODER_FACTORY is not None and (root / "teacher" / "summary.json").exists():
        R.ACTION_DECODER = R.ACTION_DECODER_FACTORY(root)
        R.write_json(root / "action_decoder.json", R.ACTION_DECODER)
        R.log(f"action decoder: {R.ACTION_DECODER}")
    if args.source_recipe == "release":
        if wanted & {"bc", "warmup"}:
            stage_warmup(root)
        if "dagger" in wanted:
            stage_release_dagger(root)
    else:
        if "bc" in wanted:
            stage_bc(root)
        if "dagger" in wanted:
            stage_dagger(root)
    if "heldout" in wanted:
        stage_heldout(root)
    final = R.selected_checkpoint_path(root, args)
    if wanted & {"validate", "logs", "adapt", "evaluate"} and not final.exists():
        raise RuntimeError("source checkpoint missing: run the dagger stage first")
    if "validate" in wanted:
        stage_validate(root, final)
    if "logs" in wanted:
        stage_logs(root, final)
    if "adapt" in wanted:
        stage_adapt(root, final)
    if "evaluate" in wanted:
        stage_evaluate(root, final)
    R.log("done")


if __name__ == "__main__":
    main()
