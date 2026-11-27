"""Where does a FADA checkpoint stall on xArm7 T1? Final TCP-goal distance and route phase."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "experiments/fada_t1")
import run_fada_t1 as R
from genedynamics.envs.adapters.transfer_task import instantiate_task
from genedynamics.tasks.transfer.observation import PublicControllerMemory, obstacle_routes
from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy
from genedynamics.solvers.single.fada.learning.task_training import portable_history

R.CONTEXT = "memory"
ck_path, robot = sys.argv[1], sys.argv[2]
mech = R.TARGET_MECHS["nominal"] if robot == "xarm7" else R.SOURCE_MECH
seeds, modes = R.eval_seeds(R.SEEDS["target_eval"], 8)
task = instantiate_task(R.TASK, robot=robot, mechanism_spec=mech, seed=seeds[0], history_len=R.HISTORY)
task.reset(tuple(seeds), seed=seeds[0]); task.set_modes(list(modes))
policy = SourceTaskPolicy.from_checkpoint(torch.load(ck_path, weights_only=False), task=task, device="cpu")
mem = PublicControllerMemory(task.spec, modes)
routes = obstacle_routes(task.spec.config.goal_position)
for _ in range(task.config.timeout_steps):
    obs = task.observe()
    mem.update(obs)
    last = obs
    result = task.step(policy.act(portable_history(task)))
    if result.done.all():
        break
p = np.asarray(last["tcp_position"]); g = np.asarray(task.spec.config.goal_position)
ph = mem.memory.phase
for i, (s, m) in enumerate(zip(seeds, modes)):
    wp = routes[m, ph[i]]
    print(f"seed {s} mode {m}: phase {ph[i]}  dist_goal {100*np.linalg.norm(p[i]-g):5.1f} cm  "
          f"dist_waypoint {100*np.linalg.norm(p[i]-wp):5.1f} cm  tcp {np.round(p[i],3)}")
print("outcomes", task.evaluate()["outcomes"])
