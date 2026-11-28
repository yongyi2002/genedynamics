"""Diagnostic: where does a T3 source checkpoint stall on Panda?

Replays the selection seeds one at a time with the checkpoint's own decoder and
reports, per episode, the outcome, the furthest public phase reached, the step at
which each phase was entered, and the TCP position at the end.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_fada_t3 as T3  # noqa: E402

T3.configure()
R = T3.base
from genedynamics.envs.adapters.transfer_task import instantiate_task  # noqa: E402
from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy  # noqa: E402
from genedynamics.solvers.single.fada.learning.task_training import portable_history  # noqa: E402
from genedynamics.tasks.transfer.observation import PublicControllerMemory  # noqa: E402

torch.set_num_threads(4)
path = Path(sys.argv[1])
robot = sys.argv[2] if len(sys.argv) > 2 else "panda"
checkpoint = torch.load(path, weights_only=False)
seeds, modes = R.eval_seeds(R.SEEDS["select"], 8)
for seed, mode in zip(seeds, modes):
    task = instantiate_task("T3", robot=robot, mechanism_spec=R.SOURCE_MECH, seed=seed, history_len=R.HISTORY)
    task.reset((seed,), seed=seed); task.set_modes(mode)
    policy = SourceTaskPolicy.from_checkpoint(checkpoint, task=task, device="cpu")
    observer = PublicControllerMemory(task.spec, [mode])
    entered, step = {0: 0}, 0
    while task.state.status[0] == 0:
        public = task.observe(); observer.update(public)
        phase = int(observer.memory.phase[0])
        entered.setdefault(phase, step)
        task.step(policy.act(portable_history(task))); step += 1
    p = np.asarray(public["tcp_position"])[0]
    outcome = list(task.evaluate()["outcomes"])[0]
    print(f"seed {seed} mode {mode}: {outcome:16s} steps {step:4d} phase entered at {entered} "
          f"end xyz ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})", flush=True)
