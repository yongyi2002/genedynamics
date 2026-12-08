"""Vectorized window sampling equivalent to TaskWindowDataset.__getitem__.

TaskWindowDataset builds one window per call. At batch 4096 with 1000 updates per
iteration that dominates training time, so this module gathers whole batches with
array indexing. `check_equivalence` compares every field against the original
per-item implementation for the same indices.

Window semantics (TrajectoryWindowDataset + TaskWindowDataset):
  * a trajectory with L observation frames yields L - K windows, t = 0 .. L - K - 1,
    so every window has its full K-step future inside the same trajectory;
  * history_obs: frames t-H+1 .. t, zero and invalid before the trajectory start;
  * history_act: previous_issued at the same frames, zero where invalid;
  * current_command: command at frame t;
  * future_observations: frames t+1 .. t+K; target_actions: actions t .. t+K-1.
"""
from __future__ import annotations

import numpy as np
import torch


class VectorWindows:
    def __init__(self, trajectories, *, history_len, pred_horizon_k):
        self.history_len, self.horizon = int(history_len), int(pred_horizon_k)
        rows = list(trajectories)
        counts = np.asarray([max(0, len(r.obs) - self.horizon) for r in rows], dtype=np.int64)
        if counts.sum() <= 0:
            raise RuntimeError("no valid windows")
        self.obs = np.concatenate([np.asarray(r.obs, dtype=np.float32) for r in rows])
        self.actions = np.concatenate([np.asarray(r.actions, dtype=np.float32) for r in rows])
        self.previous = np.concatenate([np.asarray(r.previous_issued, dtype=np.float32) for r in rows])
        self.command = np.concatenate([np.asarray(r.current_command, dtype=np.float32) for r in rows])

        def starts(lengths):
            return np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)

        obs_start = starts([len(r.obs) for r in rows])
        act_start = starts([len(r.actions) for r in rows])
        prev_start = starts([len(r.previous_issued) for r in rows])
        cmd_start = starts([len(r.current_command) for r in rows])
        traj = np.repeat(np.arange(len(rows)), counts)
        local = np.concatenate([np.arange(c) for c in counts if c > 0]).astype(np.int64)
        self.window_traj, self.window_t = traj, local
        self.window_obs_start = obs_start[traj]
        self.window_act_start = act_start[traj]
        self.window_prev_start = prev_start[traj]
        self.window_cmd_start = cmd_start[traj]
        self._h = np.arange(-self.history_len + 1, 1, dtype=np.int64)
        self._k = np.arange(self.horizon, dtype=np.int64)

    def __len__(self):
        return len(self.window_t)

    def gather(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        t = self.window_t[ids]
        frames = t[:, None] + self._h[None, :]
        valid = frames >= 0
        safe = np.where(valid, frames, 0)
        history_obs = self.obs[self.window_obs_start[ids][:, None] + safe] * valid[..., None]
        history_act = self.previous[self.window_prev_start[ids][:, None] + safe] * valid[..., None]
        command = self.command[self.window_cmd_start[ids] + t]
        future = self.obs[self.window_obs_start[ids][:, None] + t[:, None] + 1 + self._k[None, :]]
        target = self.actions[self.window_act_start[ids][:, None] + t[:, None] + self._k[None, :]]
        return {
            "history_obs": torch.from_numpy(np.ascontiguousarray(history_obs, dtype=np.float32)),
            "history_act": torch.from_numpy(np.ascontiguousarray(history_act, dtype=np.float32)),
            "current_command": torch.from_numpy(np.ascontiguousarray(command, dtype=np.float32)),
            "history_valid_mask": torch.from_numpy(valid),
            "future_observations": torch.from_numpy(np.ascontiguousarray(future, dtype=np.float32)),
            "target_actions": torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)),
        }

    def sample(self, batch_size, generator=None):
        ids = torch.randint(len(self), (int(batch_size),), generator=generator).numpy()
        return self.gather(ids)


class VectorLabels:
    """Oracle-shadow labels (dicts of tensors) stacked once for batched indexing."""

    def __init__(self, labels):
        self.labels = list(labels)
        self.arrays = {key: torch.stack([label[key] for label in self.labels]) for key in self.labels[0]} \
            if self.labels else {}

    def __len__(self):
        return len(self.labels)

    def gather(self, ids):
        index = torch.as_tensor(np.asarray(ids, dtype=np.int64))
        return {key: value[index] for key, value in self.arrays.items()}

    def sample(self, batch_size, generator=None):
        return self.gather(torch.randint(len(self), (int(batch_size),), generator=generator).numpy())


def check_equivalence(trajectories, *, history_len, pred_horizon_k, count=2000, seed=0):
    """Compare every field of VectorWindows with TaskWindowDataset for the same indices."""
    from genedynamics.solvers.single.fada.learning.task_training import TaskWindowDataset
    reference = TaskWindowDataset(trajectories, history_len=history_len, pred_horizon_k=pred_horizon_k)
    vector = VectorWindows(trajectories, history_len=history_len, pred_horizon_k=pred_horizon_k)
    if len(reference) != len(vector):
        return dict(equal=False, reason=f"length {len(reference)} vs {len(vector)}")
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(vector), size=min(count, len(vector)), replace=False)
    # Include each trajectory's first and last window, where padding and horizons matter.
    edges = np.concatenate(([0], np.cumsum(reference.sample_counts)))
    ids = np.unique(np.concatenate((ids, edges[:-1], edges[1:] - 1)))
    ids = ids[(ids >= 0) & (ids < len(vector))]
    batch = vector.gather(ids)
    mismatched = {}
    for position, index in enumerate(ids.tolist()):
        item = reference[index]
        for key, value in item.items():
            if not torch.equal(value, batch[key][position]):
                mismatched[key] = mismatched.get(key, 0) + 1
    return dict(equal=not mismatched, checked=len(ids), windows=len(vector), mismatched=mismatched)
