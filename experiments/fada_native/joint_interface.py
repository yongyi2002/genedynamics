"""Joint-conditioned command interface for FADA (interface variant, not the paper's chart).

The public controller memory (53-D, guide_observation.public_memory) is extended with
the robot's current arm joint state through a fixed, explicit adapter:

    7 joint angles + 7 joint velocities + 7 validity mask bits = 21 dims
    command = 14 (goal pose + mode) + 53 (public memory) + 21 (joints) = 88 dims

Rules (agreed with the reviewer):
  * Joints are listed in each robot's own base-to-tip order (RobotProfile.actuated_joints)
    and padded to 7 slots. A slot index does NOT imply the same posture or role across
    robots; normalization does not make the features semantically aligned.
  * Angles of joints with finite position limits are scaled to [-1, 1] by those limits,
    read from the robot MJCF. A joint without finite limits is represented as the
    wrapped angle divided by pi.
  * Velocities are scaled by a known speed limit, never by the angle limits: the task's
    declared joint_speed_limit when the task has one (T1: 2.5 rad/s), otherwise the
    pre-declared fixed scale DECLARED_VELOCITY_SCALE.
  * The mask is 1 for an existing joint and 0 for a padded slot, so a padded zero is
    distinguishable from a joint at mid-range.
  * Only the current joint state is used (no joint history).
  * Only fixed-arm robots are bound here; Go2+Z1 needs its arm joints selected through
    the robot binding (no floating base, quaternion or leg joints) before T4 can use it.

The IDM only reads the command when idm_use_current_command_for_history is enabled;
the pipeline turns it on for this interface, so the IDM then sees the whole command
(goal, public memory and joints).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

VERSION = "joint-conditioned-command-v1"
MAX_ARM_JOINTS = 7
FEATURE_DIM = 3 * MAX_ARM_JOINTS
DECLARED_VELOCITY_SCALE = 2.5  # rad/s, same value as the T1 declared joint speed limit


@lru_cache(maxsize=None)
def arm_binding(robot):
    """Joint names, finite-limit flags and ranges of the robot's actuated arm joints."""
    import mujoco
    if robot == "panda":
        from genedynamics.robots.panda.profile import panda_profile as profile
    elif robot == "xarm7":
        from genedynamics.robots.xarm7.profile import xarm7_profile as profile
    elif robot == "ur5e":
        from genedynamics.robots.ur5e.profile import ur5e_profile as profile
    else:
        raise NotImplementedError(f"joint-conditioned interface has no arm binding for {robot!r} yet")
    prof = profile()
    model = mujoco.MjModel.from_xml_path(prof.model_path())
    names, limited, low, high = [], [], [], []
    for joint in prof.actuated_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        names.append(joint)
        limited.append(bool(model.jnt_limited[jid]) and np.all(np.isfinite(model.jnt_range[jid])))
        low.append(float(model.jnt_range[jid][0]))
        high.append(float(model.jnt_range[jid][1]))
    if len(names) > MAX_ARM_JOINTS:
        raise ValueError(f"{robot} has {len(names)} arm joints; the interface supports {MAX_ARM_JOINTS}")
    return dict(robot=robot, joints=tuple(names), limited=np.asarray(limited), low=np.asarray(low),
                high=np.asarray(high))


def velocity_scale(spec):
    return float(getattr(spec.config, "joint_speed_limit", DECLARED_VELOCITY_SCALE))


def joint_features(public, spec):
    """(B, 21) features: normalized angles, normalized velocities, validity mask."""
    binding = arm_binding(spec.config.robot)
    n = len(binding["joints"])
    q = np.asarray(public["joint_position"], dtype=np.float64)
    qd = np.asarray(public["joint_velocity"], dtype=np.float64)
    if q.shape[-1] != n or qd.shape[-1] != n:
        raise ValueError(f"public joint state has {q.shape[-1]}/{qd.shape[-1]} entries, binding expects {n}")
    angle = np.where(binding["limited"],
                     2.0 * (q - binding["low"]) / (binding["high"] - binding["low"]) - 1.0,
                     np.angle(np.exp(1j * q)) / np.pi)
    speed = qd / velocity_scale(spec)
    batch = q.shape[0]
    out = np.zeros((batch, FEATURE_DIM), dtype=np.float32)
    out[:, :n] = angle
    out[:, MAX_ARM_JOINTS:MAX_ARM_JOINTS + n] = speed
    out[:, 2 * MAX_ARM_JOINTS:2 * MAX_ARM_JOINTS + n] = 1.0
    return out


class JointConditionedMemory:
    """Public controller memory followed by the 21-D joint features."""

    version = VERSION

    def __init__(self, spec, modes):
        from genedynamics.tasks.transfer.guide_observation import public_memory
        self.spec = spec
        self.base = public_memory(spec, modes)
        arm_binding(spec.config.robot)  # fail early for unsupported robots

    def update(self, public):
        context = np.asarray(self.base.update(public), dtype=np.float32)
        return np.concatenate((context, joint_features(public, self.spec)), axis=-1).astype(np.float32)

    def __getattr__(self, name):  # reset/get_state/restore/reorder/memory of the base observer
        if name == "base" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.base, name)


def joint_memory_factory(spec, modes):
    return JointConditionedMemory(spec, modes)


def joint_context_sequence(public, spec, mode):
    memory = JointConditionedMemory(spec, [mode])
    return np.stack([memory.update({key: np.asarray(value)[i:i + 1] for key, value in public.items()})[0]
                     for i in range(len(public["tcp_position"]))])


def describe(spec):
    binding = arm_binding(spec.config.robot)
    return dict(version=VERSION, robot=binding["robot"], joints=list(binding["joints"]),
                limited=binding["limited"].tolist(), low=binding["low"].tolist(), high=binding["high"].tolist(),
                velocity_scale=velocity_scale(spec),
                velocity_scale_source="task joint_speed_limit" if hasattr(spec.config, "joint_speed_limit")
                else "declared fixed scale", feature_dim=FEATURE_DIM, command_dim=14 + 53 + FEATURE_DIM)
