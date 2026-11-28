"""Local CPU FADA pipeline on T2 (guided_contact_alignment), Panda to xArm7.

Starts from the T3 configuration (experiments/fada_t3/run_fada_t3.py) and replaces:

  TASK              : "T2" (dual-channel guided contact; mode 0 x-first, mode 1 y-first)
  teacher_factory   : PublicGuideFeedbackPolicy, the public T2 guide teacher. It runs the
                      same GuidePublicMemory that forms the 67-D command chart; its phase
                      is exposed as `memory.phase` for oracle-shadow DAgger
  reference_policy  : PublicGuideWrenchProjectionPolicy, the best public xArm7 guide
                      controller found in a sweep of the repository's T2 controllers
  SEEDS             : 22xxxxxx blocks
  RESULTS_ROOT      : results/_local/fada_t2/<run>/

PublicTeacher has no T2 recipe that succeeds on Panda, so it is not used here. The
guide teacher always requests 5 N, so the force deadzone factory returns no decoder
and actions stay continuous.

Usage:
  JAX_PLATFORMS=cpu python experiments/fada_t2/run_fada_t2.py --run v0 --context memory [--stages all]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fada_t3"))
import run_fada_t3 as T3  # noqa: E402

from genedynamics.tasks.transfer.controllers.guide_feedback import PublicGuideFeedbackPolicy  # noqa: E402
from genedynamics.tasks.transfer.controllers.guide_wrench_projection import (  # noqa: E402
    PublicGuideWrenchProjectionPolicy,
)


class GuideTeacher(PublicGuideFeedbackPolicy):
    """PublicGuideFeedbackPolicy exposing its GuidePublicMemory state as `memory`."""

    @property
    def memory(self):
        return self.observer.memory

    def act(self, public):
        # Single-row 13-D action, matching PublicTeacher and the student in DAgger mixtures.
        return super().act(public)[0]


def teacher_factory(task, mode):
    return GuideTeacher(task.spec, modes=[mode])


def reference_policy(task, mode):
    return PublicGuideWrenchProjectionPolicy(task.spec, modes=[mode])


def configure():
    T3.configure()
    base = T3.base
    base.TASK = "T2"
    base.RESULTS_ROOT = Path("results/_local/fada_t2")
    base.REFERENCE_NAME = "guide_wrench_projection (scripted)"
    base.SEEDS = dict(teacher=22000000, teacher_val=22100000, dagger=22200000, source_eval=22300000,
                      logs=22400000, target_eval=22500000, select=22600000, heldout=22700000,
                      rerank=22800000)
    base.teacher_factory = teacher_factory
    base.reference_policy = reference_policy
    base.__doc__ = __doc__


def main():
    if any(arg == "knownbody" or arg.startswith("--memory=knownbody") for arg in sys.argv[1:]):
        raise SystemExit("--memory knownbody is the T1 obstacle memory; use the generic memory on T2")
    configure()
    if "--continuous-force" in sys.argv:
        sys.argv.remove("--continuous-force")
    T3.base.main()


if __name__ == "__main__":
    main()
