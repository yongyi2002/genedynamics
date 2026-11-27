"""Route 1 stall on xArm7: what action does FADA emit vs the feedback controller near waypoint 1?"""
import sys
import numpy as np
import torch
sys.path.insert(0, "experiments/fada_t1")
import run_fada_t1 as R
from genedynamics.envs.adapters.transfer_task import instantiate_task
from genedynamics.tasks.transfer.observation import obstacle_routes
from genedynamics.tasks.transfer.controllers.obstacle_feedback import PublicObstacleFeedbackPolicy, OBSTACLE_BOUNDS
from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy
from genedynamics.solvers.single.fada.learning.task_training import portable_history

R.CONTEXT = "memory"
seed, mech = R.SEEDS["target_eval"] + 1, R.TARGET_MECHS["nominal"]


def episode(kind, ckpt=None):
    task = instantiate_task(R.TASK, robot="xarm7", mechanism_spec=mech, seed=seed, history_len=R.HISTORY)
    task.reset((seed,), seed=seed); task.set_modes(1)
    if kind == "feedback":
        pol = PublicObstacleFeedbackPolicy(task.spec, modes=[1]); act = lambda: pol.act(task.observe())
    else:
        pol = SourceTaskPolicy.from_checkpoint(torch.load(ckpt, weights_only=False), task=task, device="cpu")
        act = lambda: pol.act(portable_history(task))
    wp1 = obstacle_routes(task.spec.config.goal_position)[1, 1]
    rows = []
    while task.state.status[0] == 0:
        o = task.observe(); a = np.asarray(act(), dtype=np.float64).reshape(-1)
        p = np.asarray(o["tcp_position"])[0]
        rows.append(dict(d=np.linalg.norm(p - wp1), a=a, dirn=(wp1 - p) / max(np.linalg.norm(wp1 - p), 1e-9),
                         ref=np.linalg.norm(np.asarray(o["reference_position"])[0] - p),
                         f=np.linalg.norm(np.asarray(o["measured_wrench"])[0, :3])))
        task.step(a[None].astype(np.float32))
    return rows, task.evaluate()["outcomes"]


def summarize(label, rows, outcome):
    near = [r for r in rows if 0.012 <= r["d"] < 0.03]
    if not near:
        print(f"== {label}: {outcome}, never within 1.2-3 cm"); return
    A = np.stack([r["a"] for r in near]); D = np.stack([r["dirn"] for r in near])
    v_toward = np.einsum("ni,ni->n", A[:, 0:3], D)
    print(f"== {label}: {outcome}, {len(near)} ticks at 1.2-3 cm from wp1")
    print(f"   commanded linear speed |v| {1000*np.linalg.norm(A[:,0:3],axis=1).mean():6.1f} mm/s (bound {1000*OBSTACLE_BOUNDS[0]:.0f}), "
          f"toward wp1 {1000*v_toward.mean():+6.1f} mm/s")
    print(f"   log-stiffness (6, bound +-1): {np.round(A[:,6:12].mean(0),2)}   force setpoint {A[:,12].mean():+.2f}")
    sat = (np.abs(A) >= 0.98 * OBSTACLE_BOUNDS).mean(0)
    print(f"   fraction of ticks at bound per dim: {np.round(sat,2)}")
    print(f"   |tcp - reference| {100*np.mean([r['ref'] for r in near]):.2f} cm   |contact force| {np.mean([r['f'] for r in near]):.2f} N")


v3 = "results/_local/fada_t1/v3"
summarize("feedback controller", *episode("feedback"))
summarize("FADA v3noise full 120s", *episode("fada", "results/_local/fada_t1/v3noise/adapt/nominal_120s_full/checkpoint.pt"))
summarize("FADA v3noise lora 120s", *episode("fada", "results/_local/fada_t1/v3noise/adapt/nominal_120s_lora/checkpoint.pt"))
summarize("FADA v3 full 120s", *episode("fada", f"{v3}/adapt/nominal_120s_full/checkpoint.pt"))
