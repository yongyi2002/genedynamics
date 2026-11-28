"""Diagnostic: how does a T2 source checkpoint fail on Panda when it acts alone?

Replays selection seeds with the student only and reports, per episode, the outcome,
failure step, the public guide phase reached, peak measured normal and lateral force,
and the student's last commanded velocity.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_fada_t2 as T2  # noqa: E402

T2.configure()
R = T2.T3.base
from genedynamics.envs.adapters.transfer_task import instantiate_task  # noqa: E402
from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy  # noqa: E402
from genedynamics.solvers.single.fada.learning.task_training import portable_history  # noqa: E402
from genedynamics.tasks.transfer.guide_observation import public_memory  # noqa: E402

torch.set_num_threads(2)
checkpoint = torch.load(sys.argv[1], weights_only=False)
robot = sys.argv[2] if len(sys.argv) > 2 else "panda"
count = int(sys.argv[3]) if len(sys.argv) > 3 else 4
seeds, modes = R.eval_seeds(R.SEEDS["select"], count)
for seed, mode in zip(seeds, modes):
    task = instantiate_task("T2", robot=robot, mechanism_spec=R.SOURCE_MECH, seed=seed, history_len=R.HISTORY)
    task.reset((seed,), seed=seed); task.set_modes(mode)
    policy = SourceTaskPolicy.from_checkpoint(checkpoint, task=task, device="cpu", memory_factory=public_memory)
    observer = public_memory(task.spec, [mode])
    step, peak_n, peak_t, action = 0, 0.0, 0.0, np.zeros(13)
    while task.state.status[0] == 0:
        public = task.observe(); observer.update(public)
        w = np.asarray(public["measured_wrench"])[0]
        peak_n, peak_t = max(peak_n, abs(w[2])), max(peak_t, float(np.linalg.norm(w[:2])))
        action = policy.act(portable_history(task))[0]
        task.step(action); step += 1
    p = np.asarray(public["tcp_position"])[0]
    print(f"seed {seed} mode {mode}: {list(task.evaluate()['outcomes'])[0]:28s} step {step:4d} "
          f"phase {int(observer.memory.phase[0])} peak normal {peak_n:6.1f} N lateral {peak_t:6.1f} N "
          f"xyz ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) last v ({1000*action[0]:.0f}, {1000*action[1]:.0f}, {1000*action[2]:.0f}) mm/s "
          f"force cmd {action[12]:.2f}", flush=True)
