"""Source training in the structure of the FADA release, for scripted-oracle FADA.

Implements SPEC_task_joint_v1.md Section 2 on top of the repository's
NativeRoutedTaskPlannerIDMTrainer (release two-pass update, oracle-only planner
routing, executed trajectories for the IDM):

  * AugmentedNativeTrainer: release augmentation switched on with robot-arm
    magnitudes (uniform observation noise, small-rotation orientation noise,
    action noise in normalized space clipped to [-1, 1], history/future step
    masking 0.2). The joint validity mask and controller feedback get no noise.
  * route_bundle: the release batch routing (offline 0.2, executed / shadow
    0.5 / 0.5) with vectorized sources; same keys and counts as
    sample_native_source_batches.
  * collect_dagger_env: one logical environment for one iteration. The student
    acts every step with Gaussian exploration noise (normalized action space);
    the scripted teacher labels every step with a 6-step shadow branch; episodes
    that end early are reset with the next seed until the step budget is used.
  * split_groups: episode-level keep / validation split; shadow labels follow
    their episode.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import torch

from genedynamics.learning.datasets.transfer.chart import (
    JOINT_MASK_SLICE, MAX_ARM_JOINTS, TASK_JOINT_V1, active_observation_chart, spec_binding, velocity_scale)
from genedynamics.solvers.single.fada.learning.native_task_training import (
    ROUTING_VERSION, NativeRoutedTaskPlannerIDMTrainer, SourceBatchRouter)

AUGMENTATION = dict(
    history_mask_ratio=0.2, future_mask_ratio=0.2, action_noise_level=0.01,
    position_m=1e-3, rotation_rad=0.01, linear_velocity=0.01, angular_velocity=0.05,
    force_n=0.5, torque_nm=0.05, joint_angle_rad=0.02, joint_velocity=0.4)
EXPLORATION_SIGMA = 0.05


# ------------------------------------------------------------------ trainer ---
def _skew_exp(rotvec):
    """Rotation matrices for a batch of rotation vectors (..., 3), Rodrigues formula."""
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True).clamp_min(1e-12)
    axis = rotvec / theta
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(rotvec.shape[:-1] + (3, 3))
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand_as(k)
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return eye + s * k + (1 - c) * (k @ k)


class AugmentedNativeTrainer(NativeRoutedTaskPlannerIDMTrainer):
    """Release augmentation on the normalized task chart (inputs are normalized once)."""

    def __init__(self, *args, spec, augmentation=AUGMENTATION, **kwargs):
        super().__init__(*args, **kwargs)
        self.augmentation = dict(augmentation)
        self.cfg.augment_history_mask_ratio = float(augmentation["history_mask_ratio"])
        self.cfg.augment_future_mask_ratio = float(augmentation["future_mask_ratio"])
        self.cfg.augment_action_noise_level = float(augmentation["action_noise_level"])
        stats = self.statistics["obs_norm_stats"]
        mean, std = stats["obs_mean"].float(), stats["obs_std"].float()
        a = self.augmentation
        amp = torch.zeros_like(std)
        for sl, value in ((slice(0, 3), a["position_m"]), (slice(12, 15), a["linear_velocity"]),
                          (slice(15, 18), a["angular_velocity"]), (slice(18, 21), a["force_n"]),
                          (slice(21, 24), a["torque_nm"]), (slice(24, 27), a["position_m"]),
                          (slice(27, 30), a["linear_velocity"]), (slice(30, 33), a["angular_velocity"])):
            amp[sl] = value / std[sl]
        # 3:12 orientation: small rotation instead (orthonormality); 33:35 controller feedback: none.
        if active_observation_chart() == TASK_JOINT_V1:
            binding = spec_binding(spec)
            n = len(binding["joints"])
            span = torch.as_tensor(binding["high"] - binding["low"], dtype=amp.dtype)
            angle = torch.where(torch.as_tensor(binding["limited"]), 2.0 * a["joint_angle_rad"] / span,
                                torch.full_like(span, a["joint_angle_rad"] / np.pi))
            amp[35:35 + n] = angle / std[35:35 + n]
            amp[35 + MAX_ARM_JOINTS:35 + MAX_ARM_JOINTS + n] = a["joint_velocity"] / velocity_scale(spec) \
                / std[35 + MAX_ARM_JOINTS:35 + MAX_ARM_JOINTS + n]
            amp[JOINT_MASK_SLICE] = 0.0  # binding constant: never noised
        self._noise_amplitude = amp.to(self.device)
        self._rot_mean = mean[3:12].to(self.device)
        self._rot_std = std[3:12].to(self.device)

    def _build_augment_noise_scales(self):
        return self._noise_amplitude

    def _apply_obs_noise(self, obs):
        noisy = super()._apply_obs_noise(obs)
        # Orientation: R' = R_noise @ R in physical units, rotation vector uniform +-rotation_rad.
        physical = noisy[..., 3:12] * self._rot_std + self._rot_mean
        rotation = physical.reshape(physical.shape[:-1] + (3, 3))
        rotvec = (torch.rand(rotation.shape[:-2] + (3,), device=obs.device, dtype=obs.dtype) * 2 - 1) \
            * float(self.augmentation["rotation_rad"])
        rotated = (_skew_exp(rotvec) @ rotation).reshape(physical.shape)
        noisy = noisy.clone()
        noisy[..., 3:12] = (rotated - self._rot_mean) / self._rot_std
        return noisy

    def _apply_action_noise(self, actions):
        level = float(self.cfg.augment_action_noise_level)
        if level <= 0.0:
            return actions
        return (actions + (torch.rand_like(actions) * 2.0 - 1.0) * level).clamp(-1.0, 1.0)


def route_bundle(offline, real, shadows, batch_size, *, offline_ratio=0.2, online_real_ratio=0.5, generator=None, suboptimal=None, suboptimal_shadows=None):
    """Release routing with vectorized sources (same structure as sample_native_source_batches)."""
    router = SourceBatchRouter(batch_size, offline_ratio, online_real_ratio)
    if suboptimal is not None:
        if not len(suboptimal) or suboptimal_shadows is None or not len(suboptimal_shadows):
            raise ValueError("both real and relabeled suboptimal sources required")
        router.suboptimal_enabled = router.planner_suboptimal_enabled = True
        router.cfg.planner_suboptimal_batch_ratio = router.cfg.idm_suboptimal_batch_ratio = .375
        router.cfg.warmup_planner_suboptimal_batch_ratio = router.cfg.warmup_idm_suboptimal_batch_ratio = .75
    mixed = real is not None and len(real) > 0 and shadows is not None and len(shadows) > 0
    mode = "mixed" if mixed else "offline"
    pc, ic = router._planner_batch_counts(mode=mode), router._idm_batch_counts(mode=mode)

    def cat(parts):
        return parts[0] if len(parts) == 1 else {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    planner_parts = []
    if pc["optimal"]:
        planner_parts.append(offline.sample(pc["optimal"], generator))
    if pc["suboptimal"]:
        planner_parts.append(suboptimal_shadows.sample(pc["suboptimal"], generator))
    if pc["online"]:
        planner_parts.append(shadows.sample(pc["online"], generator))
    idm = {}
    if ic["optimal"]:
        idm["optimal"] = offline.sample(ic["optimal"], generator)
    if ic["suboptimal"]:
        idm["suboptimal"] = suboptimal.sample(ic["suboptimal"], generator)
    if ic["suboptimal_expert"]:
        idm["suboptimal_expert"] = suboptimal_shadows.sample(ic["suboptimal_expert"], generator)
    if ic["online"]:
        idm["online"] = shadows.sample(ic["online"], generator)
    if ic["online_trajectory"]:
        idm["online_trajectory"] = real.sample(ic["online_trajectory"], generator)
    return dict(planner=cat(planner_parts), idm_sources=idm, planner_counts=pc, idm_counts=ic, mode=mode,
                routing_version=ROUTING_VERSION)


def action_metrics(trainer, windows, count, seed):
    """First-action errors on held-out windows: IDM with the true future vs the planner future."""
    if windows is None or len(windows) == 0:
        return None
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randperm(len(windows), generator=generator)[:count].numpy()
    batch = trainer.normalize(windows.gather(ids))
    inputs = (batch["history_obs"], batch["history_act"], batch["current_command"])
    trainer.model.eval()
    with torch.no_grad():
        with_true = trainer.model(*inputs, history_valid_mask=batch["history_valid_mask"],
                                  future_obs_override=batch["future_observations"])[:, 0]
        with_plan = trainer.model(*inputs, history_valid_mask=batch["history_valid_mask"])[:, 0]
    trainer.model.train()
    target = batch["target_actions"][:, 0]
    return dict(windows=int(len(ids)), idm_true_future_mse=float(((with_true - target) ** 2).mean()),
                deployed_planner_future_mse=float(((with_plan - target) ** 2).mean()),
                planner_vs_true_future_action_gap=float(((with_plan - with_true) ** 2).mean()))


def split_groups(groups, *, keep_ratio, val_ratio, seed):
    """Episode-level split. Returns (train, val, dropped) lists of groups."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    keep = order[:int(round(len(groups) * keep_ratio))] if keep_ratio < 1.0 else order
    dropped = [groups[i] for i in order if i not in set(keep.tolist())]
    n_val = int(round(len(keep) * val_ratio))
    val = [groups[i] for i in keep[:n_val]]
    train = [groups[i] for i in keep[n_val:]]
    return train, val, dropped


# --------------------------------------------------------------- collection ---
_WORKER = SimpleNamespace(ready=False)


def init_worker(setup):
    """Process initializer: rebuild the pipeline hooks of the parent run."""
    import sys
    sys.path.insert(0, setup["native_dir"])
    import run_fada_native as N
    from genedynamics.learning.datasets.transfer.chart import set_observation_chart
    torch.set_num_threads(1)
    set_observation_chart(setup["observation_chart"])
    N.ARGS = SimpleNamespace(**setup["args"])
    N.R = N.load_base(setup["task"])
    N.R.CONTEXT, N.R.MEMORY = "memory", "generic"
    N.R.SEEDS = dict(setup["seeds"])
    N.R.ACTION_DECODER = setup["action_decoder"]
    N.install_interface()
    import ppo_integration
    ppo_integration.install(N)
    _WORKER.N, _WORKER.ready = N, True


def collect_dagger_env(job):
    """One logical environment, one iteration: student rollout with per-step shadow labels."""
    from copy import deepcopy
    from genedynamics.envs.adapters.transfer_task import CpuTaskAdapter, instantiate_task
    from genedynamics.learning.datasets.transfer.chart import portable_observation
    from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy, bind_source_action
    from genedynamics.solvers.single.fada.learning.task_training import (
        TaskTrajectory, portable_history, task_action_bounds)
    N = _WORKER.N
    R = N.R
    checkpoint = torch.load(job["checkpoint_path"], weights_only=False) if job["checkpoint_path"] else {"cfg": {"pred_horizon": R.HORIZON}}
    deployment = deepcopy(checkpoint)
    if R.ACTION_DECODER is not None:
        deployment.setdefault("genedynamics_task_adapter", {})["action_decoder"] = dict(R.ACTION_DECODER)
    horizon, budget = int(checkpoint["cfg"]["pred_horizon"]), int(job["steps"])
    noise_rng = np.random.default_rng(job["noise_seed"])
    groups, counts = [], dict(student_controls=0, shadow_branch_controls=0, labels=0, dropped_labels=0,
                              episodes=0, completed_episodes=0, truncated_episodes=0, preparation_controls=0)
    used, episode = 0, 0
    while used < budget:
        if episode >= job.get("seed_block", budget):
            raise RuntimeError(f"job {job['env_index']} ran out of its {job.get('seed_block', budget)} seeds")
        seed = job["seed_base"] + episode
        mode = job.get("fixed_mode", (job["env_index"] + episode) % 2)
        mechanism = N.sampled_mechanism(seed)
        task = instantiate_task(R.TASK, robot="panda", mechanism_spec=mechanism, seed=seed, history_len=R.HISTORY)
        prep_before = task.lifetime_accounting.get("preparation_control_steps", 0)
        task.reset((seed,), seed=seed)
        task.set_modes(mode)
        counts["preparation_controls"] += task.lifetime_accounting.get("preparation_control_steps", 0) - prep_before
        teacher = R.teacher_factory(task, mode)
        if job.get("behavior_checkpoint"):
            from ppo_teacher import PPOTeacher
            student = PPOTeacher(task, mode, job["behavior_checkpoint"])
        else:
            student = SourceTaskPolicy.from_checkpoint(deployment, task=task, device="cpu",
                                                       memory_factory=R.memory_factory())
        observer = R.memory_factory()(task.spec, [mode])
        branch = CpuTaskAdapter(task.spec, mechanism_spec=task._provider.mechanism, seed=seed,
                                history_len=task.history_len)
        low, high = task_action_bounds(task)
        half = (high - low) / 2.0
        public_rows, actions, labels = [task.observe()], [], []
        while task.state.status[0] == 0 and used < budget:
            public = task.observe()
            history = portable_history(task)
            history["current_command"] = np.concatenate(
                (history["current_command"], observer.update(public)), axis=-1).astype(np.float32)
            # Per-step oracle label: copy the teacher before it sees this step, roll a 6-step branch.
            branch.restore_checkpoint(task.get_checkpoint())
            if hasattr(teacher, "fork"):
                expert = teacher.fork(branch)
            else:
                expert = type(teacher).__new__(type(teacher))
                expert.__dict__ = {k: deepcopy(v) for k, v in teacher.__dict__.items() if k != "task"}
                expert.task = branch
            future, expert_actions = [], []
            for _ in range(horizon):
                if branch.state.status[0] != 0:
                    break
                action = expert.act(branch.observe())
                result = branch.step(action)
                future.append(portable_observation(result.observation, spec=task.spec)[0])
                expert_actions.append(np.asarray(action, dtype=np.float32).reshape(-1))
            counts["shadow_branch_controls"] += len(expert_actions)
            if len(future) == horizon:
                labels.append({
                    "history_obs": torch.from_numpy(history["history_obs"][0].astype(np.float32)),
                    "history_act": torch.from_numpy(history["history_act"][0].astype(np.float32)),
                    "history_valid_mask": torch.from_numpy(history["history_valid_mask"][0]),
                    "current_command": torch.from_numpy(history["current_command"][0]),
                    "future_observations": torch.as_tensor(np.asarray(future), dtype=torch.float32),
                    "target_actions": torch.as_tensor(np.asarray(expert_actions), dtype=torch.float32)})
            else:
                counts["dropped_labels"] += 1
            teacher.act(public)  # keep the teacher's own memory on the executed trajectory
            action = np.asarray(student.act(public) if job.get("behavior_checkpoint")
                                else student.act(portable_history(task))[0], dtype=np.float32)
            action = np.clip(action + noise_rng.normal(0.0, job["sigma"], action.shape) * half, low, high)
            if R.ACTION_DECODER is not None:
                action = bind_source_action(task, action, R.ACTION_DECODER)
            result = task.step(np.asarray(action, dtype=np.float32).reshape(1, -1))
            actions.append(np.asarray(action, dtype=np.float32).reshape(-1))
            public_rows.append(result.observation)
            used += 1
        counts["student_controls"] += len(actions)
        counts["episodes"] += 1
        counts["completed_episodes" if task.state.status[0] != 0 else "truncated_episodes"] += 1
        if actions:
            obs = np.concatenate([portable_observation(row, spec=task.spec) for row in public_rows])
            previous = np.concatenate([row["previous_action"] for row in public_rows])
            command = np.concatenate([np.concatenate((row["goal_position"], row["goal_rotation"].reshape(1, 9),
                                                      np.eye(2, dtype=np.float32)[mode][None]), axis=-1)
                                      for row in public_rows])
            row = TaskTrajectory(obs, np.asarray(actions), command, previous, "dagger_executed_student")
            row = R.with_context(row, public_rows, mode, task.spec)
            outcome = list(task.evaluate()["outcomes"]) if task.state.status[0] != 0 else ["truncated"]
            groups.append(dict(env=job["env_index"], seed=seed, mode=mode, outcome=outcome[0],
                               trajectory=row, labels=labels, mechanism=dict(
                                   servo_gain=mechanism.servo_gain, delay_steps=mechanism.delay_steps,
                                   payload_mass=mechanism.payload_mass)))
            counts["labels"] += len(labels)
        episode += 1
    # Labels cross the process boundary as numpy arrays: torch tensors would go through torch
    # shared memory, whose manager daemons (macOS) keep the resource tracker alive at exit.
    for group in groups:
        group["labels"] = [{key: value.numpy() for key, value in label.items()} for label in group["labels"]]
    return dict(env=job["env_index"], groups=groups, counts=counts)


def _labels_to_torch(results):
    for result in results:
        for group in result["groups"]:
            group["labels"] = [{key: torch.from_numpy(value) for key, value in label.items()}
                               for label in group["labels"]]
    return results


def run_jobs(jobs, setup, workers):
    """Run collection jobs in-process (workers <= 1) or in a spawn process pool."""
    started = time.monotonic()
    if workers <= 1:
        import run_fada_native as N
        previous_args, previous_runtime = getattr(N, "ARGS", None), getattr(N, "R", None)
        previous_threads = torch.get_num_threads()
        try:
            init_worker(setup)
            results = [collect_dagger_env(job) for job in jobs]
        finally:
            N.ARGS, N.R = previous_args, previous_runtime
            torch.set_num_threads(previous_threads)
    else:
        import multiprocessing as mp
        import os
        from concurrent.futures import ProcessPoolExecutor
        # Collection runs on CPU. Hide the GPUs from the spawned workers so none of them
        # creates a CUDA context (each context holds device memory).
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                     initializer=init_worker, initargs=(setup,)) as pool:
                results = list(pool.map(collect_dagger_env, jobs))
        finally:
            if previous is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous
    return _labels_to_torch(results), time.monotonic() - started
