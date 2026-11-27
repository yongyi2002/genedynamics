"""Route 1 (mode 1): what does the frozen planner predict when the student stalls?

At every control tick we capture the planner's predicted future TCP positions
(horizon 6 = 0.12 s) and compare with the TCP actually reached 6 ticks later.
"""
import sys
import numpy as np
import torch
sys.path.insert(0, "experiments/fada_t1")
import run_fada_t1 as R
from genedynamics.envs.adapters.transfer_task import instantiate_task
from genedynamics.tasks.transfer.observation import obstacle_routes
from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy
from genedynamics.solvers.single.fada.learning.task_training import portable_history

R.CONTEXT = "memory"
H = 6


def run(label, ckpt, robot, mech, seeds):
    task = instantiate_task(R.TASK, robot=robot, mechanism_spec=mech, seed=seeds[0], history_len=R.HISTORY)
    task.reset(tuple(seeds), seed=seeds[0]); task.set_modes([1] * len(seeds))
    policy = SourceTaskPolicy.from_checkpoint(torch.load(ckpt, weights_only=False), task=task, device="cpu")
    solver, captured = policy.solver, []
    original = solver.backend.predict
    def predict(*a, **k):
        actions, future = original(*a, **{**k, "return_obs": True})
        captured.append(np.asarray(future[:, :, 0:3], dtype=np.float64))
        return actions
    solver.predict = predict
    wp1 = obstacle_routes(task.spec.config.goal_position)[1, 1]
    tcp = []
    for _ in range(task.config.timeout_steps):
        tcp.append(np.asarray(task.observe()["tcp_position"], dtype=np.float64))
        if task.step(policy.act(portable_history(task))).done.all():
            break
    tcp = np.stack(tcp)                     # [T, B, 3]
    pred = np.stack(captured)[:len(tcp)]    # [T, B, H, 3]
    T = len(tcp) - H
    dist = np.linalg.norm(tcp - wp1, axis=-1)
    toward = (wp1 - tcp) / np.maximum(dist[..., None], 1e-9)
    pred_step = np.einsum("tbi,tbi->tb", pred[:, :, H - 1] - tcp[:len(pred)], toward[:len(pred)])
    real_step = np.einsum("tbi,tbi->tb", tcp[H:] - tcp[:-H], toward[:-H])
    pred_gap = np.linalg.norm(pred[:, :, H - 1] - wp1, axis=-1)
    print(f"== {label}: {robot}, route 1, {len(seeds)} episodes, outcome {task.evaluate()['outcomes']}")
    print("   window             dist->wp1   planner wants (toward wp1, per 0.12 s)   actually moved   planner's endpoint ->wp1")
    for lo, hi in ((0.030, 0.050), (0.020, 0.030), (0.012, 0.020), (0.0, 0.012)):
        m = (dist[:T] >= lo) & (dist[:T] < hi)
        if m.sum() == 0:
            print(f"   {100*lo:3.1f}-{100*hi:3.1f} cm           (never)"); continue
        print(f"   {100*lo:3.1f}-{100*hi:3.1f} cm  n={m.sum():5d}  {100*dist[:T][m].mean():5.2f} cm   "
              f"{1000*pred_step[:T][m].mean():+6.2f} mm                         "
              f"{1000*real_step[m].mean():+6.2f} mm       {100*pred_gap[:T][m].mean():5.2f} cm")
    tail = slice(T - 100, T)
    print(f"   last 100 ticks: dist {100*dist[tail].mean():.2f} cm, planner wants {1000*pred_step[tail].mean():+.2f} mm, "
          f"moved {1000*real_step[tail].mean():+.2f} mm, planner endpoint {100*pred_gap[tail].mean():.2f} cm from wp1, "
          f"closest approach {100*dist.min(axis=0).mean():.2f} cm")


seeds = [R.SEEDS["target_eval"] + i for i in range(4)]
v3 = "results/_local/fada_t1/v3"
run("v3 r24 source", f"{v3}/dagger/round24/checkpoint.pt", "panda", R.SOURCE_MECH, seeds)
run("v3 r24 source", f"{v3}/dagger/round24/checkpoint.pt", "xarm7", R.TARGET_MECHS["nominal"], seeds)
run("v3 full 120s adapted", f"{v3}/adapt/nominal_120s_full/checkpoint.pt", "xarm7", R.TARGET_MECHS["nominal"], seeds)
