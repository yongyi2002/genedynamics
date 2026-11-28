"""Diagnostic: where does a T4 checkpoint stall? Reports outcome, phase entry steps and end pose."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_fada_t4 as T4  # noqa: E402

T4.configure()
R = T4.T3.base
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
    task = instantiate_task("T4", robot=robot, mechanism_spec=R.SOURCE_MECH, seed=seed, history_len=R.HISTORY)
    task.reset((seed,), seed=seed); task.set_modes(mode)
    policy = SourceTaskPolicy.from_checkpoint(checkpoint, task=task, device="cpu", memory_factory=public_memory)
    observer = public_memory(task.spec, [mode])
    entered, step = {0: 0}, 0
    while task.state.status[0] == 0:
        public = task.observe(); observer.update(public)
        entered.setdefault(int(observer.memory.phase[0]), step)
        task.step(policy.act(portable_history(task))); step += 1
    p = np.asarray(public["tcp_position"])[0]
    print(f"seed {seed} mode {mode}: {list(task.evaluate()['outcomes'])[0]:16s} steps {step:4d} phase entered at {entered} "
          f"end xyz ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})", flush=True)
