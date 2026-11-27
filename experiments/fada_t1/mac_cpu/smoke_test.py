"""Local macOS CPU smoke test for the ICDT transfer tasks.

Stage 1: build each task scene, reset, and step 10 control ticks with the public
         source controller (mirrors docs/development/icdt-cold-start/cold_start_validation.json).
Stage 2: run one complete source episode of aperture_brake on Panda and report the outcome.

Outputs go to results/_mac_smoke/ (gitignored); nothing under results/ is overwritten.
"""
import json
import time
from pathlib import Path

from genedynamics.envs.adapters.transfer_task import instantiate_task
from genedynamics.tasks.transfer.aperture import (
    PublicApertureBrakePolicy,
    PublicSequentialAperturePolicy,
)
from genedynamics.tasks.transfer.runtime import MechanismSpec

NOMINAL = MechanismSpec(servo_gain=1.0, delay_steps=0, payload_mass=0.5)
OUT = Path("results/_mac_smoke")


def short_rollout(task_name, robot, actor_type, seed, controls=10, mode=0):
    started = time.perf_counter()
    task = instantiate_task(task_name, robot=robot, mechanism_spec=NOMINAL, seed=seed)
    built = time.perf_counter() - started
    actor = actor_type(task.spec, mode=mode)
    public = task.reset((seed,), seed=seed, modes=[mode])
    t0 = time.perf_counter()
    for _ in range(controls):
        public = task.step(actor.act(public)).observation
    step_ms = (time.perf_counter() - t0) / controls * 1e3
    return dict(task=task_name, robot=robot, seed=seed, controls=controls,
                status=int(task.state.status[0]), build_s=round(built, 2),
                ms_per_control=round(step_ms, 1))


def full_episode(task_name, robot, actor_type, seed, mode, start_position):
    task = instantiate_task(task_name, robot=robot, mechanism_spec=NOMINAL, seed=seed,
                            config_overrides={"start_position": tuple(start_position)})
    actor = actor_type(task.spec, mode=mode)
    public = task.reset((seed,), seed=seed, modes=[mode])
    t0 = time.perf_counter()
    steps = 0
    for steps in range(1, task.spec.config.timeout_steps + 1):
        if task.state.status[0] != 0:
            break
        public = task.step(actor.act(public)).observation
        if steps % 50 == 0:
            print(f"    control {steps}/{task.spec.config.timeout_steps}", flush=True)
    evaluation = task.evaluate()
    return dict(task=task_name, robot=robot, seed=seed, mode=mode, controls=steps,
                wall_s=round(time.perf_counter() - t0, 1), outcomes=evaluation.get("outcomes"),
                successes=evaluation.get("successes"),
                requested=evaluation.get("requested_episodes"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"stage1": [], "stage2": None}
    cases = [
        ("aperture_brake", "panda", PublicApertureBrakePolicy, 12010000),
        ("aperture_brake", "xarm7", PublicApertureBrakePolicy, 12010003),
        ("sequential_aperture_reorientation", "xarm7", PublicSequentialAperturePolicy, 12010001),
    ]
    print("==> Stage 1: build + reset + 10 controls", flush=True)
    for name, robot, actor, seed in cases:
        try:
            row = short_rollout(name, robot, actor, seed)
            row["ok"] = True
        except Exception as error:  # report and continue with the other cases
            row = dict(task=name, robot=robot, ok=False, error=f"{type(error).__name__}: {error}")
        print("   ", json.dumps(row), flush=True)
        report["stage1"].append(row)

    print("==> Stage 2: one full Panda source episode (aperture_brake)", flush=True)
    try:
        report["stage2"] = full_episode("aperture_brake", "panda", PublicApertureBrakePolicy,
                                        seed=12010100, mode=0, start_position=(0.38, -0.10, 0.55))
        report["stage2"]["ok"] = True
    except Exception as error:
        report["stage2"] = dict(ok=False, error=f"{type(error).__name__}: {error}")
    print("   ", json.dumps(report["stage2"], default=str), flush=True)

    (OUT / "smoke_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"==> Report written to {OUT / 'smoke_report.json'}", flush=True)


if __name__ == "__main__":
    main()
