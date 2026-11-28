"""Local CPU FADA pipeline on T4 (mobile_keyed_insertion_recovery), Panda to Go2+Z1.

Starts from the T3 configuration (experiments/fada_t3/run_fada_t3.py) and replaces:

  TASK              : "T4"; the Panda source is the repository's planar mobile proxy
  TARGET_ROBOT      : "go2_z1" (floating Go2 with Z1 arm, host OSQP stance WBC)
  reference_policy  : PublicMatingFeedbackPolicy, the public T3/T4 mating feedback binding
  SEEDS             : 24xxxxxx blocks
  TARGET_MECHS      : nominal, and shifted = delay 3 steps + payload 0.8 kg at servo gain 1.0
                      (Go2+Z1 stance preparation fails for servo gains below 1)
  RESULTS_ROOT      : results/_local/fada_t4/<run>/

Teacher (PublicTeacher default) and the force deadzone decoder are inherited from T3.
The 67-D memory is guide_observation.public_memory, which reuses the T3 recovery
memory for T4.

Usage:
  JAX_PLATFORMS=cpu python experiments/fada_t4/run_fada_t4.py --run v0 --context memory [--stages all]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fada_t3"))
import run_fada_t3 as T3  # noqa: E402

from genedynamics.tasks.transfer.controllers.mating_feedback import PublicMatingFeedbackPolicy  # noqa: E402


def reference_policy(task, mode):
    return PublicMatingFeedbackPolicy(task.spec, modes=[mode])


def configure():
    T3.configure()
    base = T3.base
    base.TASK = "T4"
    base.TARGET_ROBOT = "go2_z1"
    base.RESULTS_ROOT = Path("results/_local/fada_t4")
    base.REFERENCE_NAME = "mating_feedback (scripted)"
    base.SEEDS = dict(teacher=24000000, teacher_val=24100000, dagger=24200000, source_eval=24300000,
                      logs=24400000, target_eval=24500000, select=24600000, heldout=24700000,
                      rerank=24800000)
    base.reference_policy = reference_policy
    # Go2+Z1 cannot prepare its floating stance (status 9) or hits joint limits under any
    # servo gain below 1 that was tried (0.65 to 0.85), even with scripted policies, so the
    # T4 shifted cell keeps the delay and payload shift of T1/T3 at unit servo gain.
    base.TARGET_MECHS = {
        "nominal": base.MechanismSpec(servo_gain=1.0, delay_steps=0, payload_mass=0.5),
        "shifted": base.MechanismSpec(servo_gain=1.0, delay_steps=3, payload_mass=0.8),
    }
    base.__doc__ = __doc__


def main():
    if any(arg == "knownbody" or arg.startswith("--memory=knownbody") for arg in sys.argv[1:]):
        raise SystemExit("--memory knownbody is the T1 obstacle memory; use the generic memory on T4")
    configure()
    if "--continuous-force" in sys.argv:
        sys.argv.remove("--continuous-force")
    T3.base.main()


if __name__ == "__main__":
    main()
