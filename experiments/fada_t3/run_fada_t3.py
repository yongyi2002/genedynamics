"""Local CPU FADA pipeline on T3 (keyed_insertion_recovery), Panda to xArm7.

This reuses experiments/fada_t1/run_fada_t1.py stage for stage and replaces only
the task-specific hooks:

  TASK              : "T3"
  teacher_factory   : the repository's PublicTeacher for T3 (default recipe); it keeps
                      the behavior memory whose phase collect_full_dagger records
  reference_policy  : PublicBiasFeedbackPolicy with its default public specification,
                      the scripted feedback reference reported next to FADA on xArm7
  noise_bounds      : the T3 controller Box from task_action_bounds
  action decoder    : the repository's source_gap_off_deadzone force decoder, built from
                      the teacher bank (pass --continuous-force to disable; run v0 used none)
  SEEDS             : a separate seed block family (23xxxxxx) for every stage
  RESULTS_ROOT      : results/_local/fada_t3/<run>/

The public controller memory (--context memory, 67-D command) is the repository's
PublicControllerMemory, which supports T1 and T3. The T1 known-body memory does
not apply to T3, so --memory must stay "generic".

Usage:
  JAX_PLATFORMS=cpu python experiments/fada_t3/run_fada_t3.py --run v0 --context memory [--stages all]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fada_t1"))
import run_fada_t1 as base  # noqa: E402

from genedynamics.solvers.single.fada.learning.task_training import task_action_bounds  # noqa: E402
from genedynamics.tasks.transfer.controllers.cross_ebdm.policies.bias_feedback import (  # noqa: E402
    PublicBiasFeedbackPolicy,
)
from genedynamics.tasks.transfer.teachers import PublicTeacher  # noqa: E402


def teacher_factory(task, mode):
    return PublicTeacher(task, mode=mode)


def reference_policy(task, mode):
    return PublicBiasFeedbackPolicy(task.spec, modes=[mode])


def noise_bounds(task):
    return task_action_bounds(task)[1]


def force_deadzone_decoder(root):
    """The repository's `source_gap_off_deadzone` decoder built from the teacher bank.

    T3's contact runtime switches the z channel to force control whenever the force
    setpoint exceeds 0.01 N (genedynamics/tasks/transfer/contact.py, hybrid_wrench),
    so a regressed setpoint of a few tenths of a newton pins the tool at the jam
    during withdrawal. The teacher only requests 0 N or 5 N; setpoints below half the
    smallest positive teacher force are decoded as exactly 0 N.
    """
    forces = [np.load(row["path"])["actions"][:, 12]
              for row in base.read_json(root / "teacher" / "summary.json")["episodes"]
              if row["split"] == "train" and row["success"]]
    values = np.unique(np.round(np.concatenate(forces).astype(np.float64), 6))
    positive = values[values > 0]
    if not np.any(values == 0) or not len(positive):
        # No off/on force gap in the teacher bank (for example T2 always requests 5 N).
        return None
    return dict(kind="source_gap_off_deadzone", values_N=values.tolist(),
                threshold_N=float(positive.min()) / 2)


def configure():
    base.TASK = "T3"
    base.RESULTS_ROOT = Path("results/_local/fada_t3")
    base.REFERENCE_NAME = "bias_feedback (scripted)"
    base.SEEDS = dict(teacher=23000000, teacher_val=23100000, dagger=23200000, source_eval=23300000,
                      logs=23400000, target_eval=23500000, select=23600000, heldout=23700000,
                      rerank=23800000)
    base.teacher_factory = teacher_factory
    base.reference_policy = reference_policy
    base.noise_bounds = noise_bounds
    base.ACTION_DECODER_FACTORY = None if "--continuous-force" in sys.argv else force_deadzone_decoder
    base.__doc__ = __doc__


def main():
    if any(arg == "knownbody" or arg.startswith("--memory=knownbody") for arg in sys.argv[1:]):
        raise SystemExit("--memory knownbody is the T1 obstacle memory; use the generic memory on T3")
    configure()
    if "--continuous-force" in sys.argv:
        sys.argv.remove("--continuous-force")
    np.set_printoptions(precision=4)
    base.main()


if __name__ == "__main__":
    main()
