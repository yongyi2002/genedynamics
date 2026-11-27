"""Knownbody-memory stall diagnosis on xArm7 T1, plus feedback-controller per-route split."""
import sys
import numpy as np
import torch
sys.path.insert(0, "experiments/fada_t1")
import run_fada_t1 as R
from genedynamics.envs.adapters.transfer_task import instantiate_task
from genedynamics.tasks.transfer.controllers.fada.obstacle import obstacle_body_memory
from genedynamics.tasks.transfer.controllers.obstacle_feedback import routes as body_routes
from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy
from genedynamics.solvers.single.fada.learning.task_training import portable_history

R.CONTEXT, R.MEMORY = "memory", "knownbody"
seeds, modes = R.eval_seeds(R.SEEDS["target_eval"], 8)
mech = R.TARGET_MECHS["nominal"]
for label, path in (("source 0s", "results/_local/fada_t1/v3/dagger/round24/checkpoint.pt"),
                    ("full 120s", "results/_local/fada_t1/v3kb/adapt/nominal_120s_full/checkpoint.pt")):
    task = instantiate_task(R.TASK, robot="xarm7", mechanism_spec=mech, seed=seeds[0], history_len=R.HISTORY)
    task.reset(tuple(seeds), seed=seeds[0]); task.set_modes(list(modes))
    policy = SourceTaskPolicy.from_checkpoint(torch.load(path, weights_only=False), task=task, device="cpu")
    mem = obstacle_body_memory(task.spec, modes)
    rts = body_routes(task.spec)
    for _ in range(task.config.timeout_steps):
        obs = task.observe(); mem.update(obs); last = obs
        if task.step(policy.act(portable_history(task))).done.all():
            break
    p = np.asarray(last["tcp_position"]); g = np.asarray(task.spec.config.goal_position)
    ph = mem.base.phase
    print(f"== knownbody {label}")
    for i, (s, m) in enumerate(zip(seeds, modes)):
        wp = rts[m, min(ph[i], rts.shape[1] - 1)]
        print(f"  mode {m}: phase {ph[i]}  goal {100*np.linalg.norm(p[i]-g):5.1f} cm  "
              f"waypoint {100*np.linalg.norm(p[i]-wp):5.1f} cm")
ev = R.rollout_scripted("feedback", "xarm7", mech, *R.eval_seeds(R.SEEDS["target_eval"], 32))
print("feedback 32 nominal:", ev)
for m in (0, 1):
    s, _ = R.eval_seeds(R.SEEDS["target_eval"], 32)
    sub = [x for i, x in enumerate(s) if i % 2 == m]
    print(f"feedback mode {m}:", R.rollout_scripted("feedback", "xarm7", mech, sub, [m]*len(sub))["outcomes"])
