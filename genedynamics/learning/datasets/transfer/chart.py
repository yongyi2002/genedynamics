"""Shared public observation chart for transfer-task learning methods.

Two named charts are supported:

* ``task_v0`` (default): the 35-D portable physical chart. Behavior is unchanged.
* ``task_joint_v1`` (opt-in): ``task_v0`` followed by 21 arm-joint entries
  (7 normalized angles, 7 normalized velocities, 7 validity-mask bits). Defined in
  experiments/fada_native/SPEC_task_joint_v1.md.

The chart is selected by name, never inferred from a vector width. Under
``task_joint_v1`` every builder needs the task spec (to bind the executing robot's
arm joints); a call without it raises instead of silently producing 35-D data.
"""

from functools import lru_cache

import numpy as np


PORTABLE_FIELDS = (
    "tcp_position",
    "tcp_rotation",
    "tcp_twist",
    "measured_wrench",
    "body_position",
    "body_twist",
    "controller_feedback",
)
PUBLIC_CHART_VERSION = "portable-physical-state35-box-v3"
LEGACY_TO_PHYSICAL_COLUMNS = tuple(range(24)) + tuple(range(75, 86))

TASK_V0 = "task_v0"
TASK_JOINT_V1 = "task_joint_v1"
TASK_V0_WIDTH = 35
MAX_ARM_JOINTS = 7
JOINT_ENTRIES = 3 * MAX_ARM_JOINTS
CHART_WIDTHS = {TASK_V0: TASK_V0_WIDTH, TASK_JOINT_V1: TASK_V0_WIDTH + JOINT_ENTRIES}
JOINT_ANGLE_SLICE = slice(TASK_V0_WIDTH, TASK_V0_WIDTH + MAX_ARM_JOINTS)
JOINT_VELOCITY_SLICE = slice(TASK_V0_WIDTH + MAX_ARM_JOINTS, TASK_V0_WIDTH + 2 * MAX_ARM_JOINTS)
JOINT_MASK_SLICE = slice(TASK_V0_WIDTH + 2 * MAX_ARM_JOINTS, TASK_V0_WIDTH + JOINT_ENTRIES)
DECLARED_VELOCITY_SCALE = 2.5  # rad/s; equals the T1 declared joint speed limit

_ACTIVE_CHART = TASK_V0


def set_observation_chart(name):
    """Select the chart used by every builder in this process."""
    global _ACTIVE_CHART
    if name not in CHART_WIDTHS:
        raise ValueError(f"unknown observation chart {name!r}")
    _ACTIVE_CHART = name


def active_observation_chart():
    return _ACTIVE_CHART


def chart_width(name=None):
    return CHART_WIDTHS[name or _ACTIVE_CHART]


# Full public joint state layouts of the composite (non fixed-arm) robots, from their task
# models (transfer_workcell/contact_workcell.py, floating_workcell.py):
#   mobile Panda (T4 source): qpos = qvel = [base_x, base_y, base_yaw, joint1..joint7]
#   Go2+Z1 (T4 target): qpos = [free base 7, 12 leg joints, z1 joint1..6],
#                       qvel = [free base 6, 12 leg joints, z1 joint1..6]
# Only the arm joints enter the chart; base, floating-base and leg coordinates never do.
_COMPOSITE_LAYOUTS = {
    ("panda", True): dict(arm_qpos_start=3, arm_dof_start=3, qpos_width=10, dof_width=10),
    ("go2_z1", True): dict(arm_qpos_start=19, arm_dof_start=18, qpos_width=25, dof_width=24),
}


def _mjcf_limits(model, names):
    import mujoco
    limited, low, high = [], [], []
    for name in names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"joint {name!r} not found")
        rng = np.asarray(model.jnt_range[jid], dtype=np.float64)
        limited.append(bool(model.jnt_limited[jid]) and bool(np.all(np.isfinite(rng))))
        low.append(float(rng[0]))
        high.append(float(rng[1]))
    return np.asarray(limited), np.asarray(low), np.asarray(high)


@lru_cache(maxsize=None)
def arm_binding(robot, mobile=False):
    """Arm joints of the executing robot, in base-to-tip order, with MJCF limits.

    ``qpos_index``/``dof_index`` select these joints from the robot's full public
    ``joint_position``/``joint_velocity`` vectors, whose expected widths are
    ``qpos_width``/``dof_width``. For a fixed-arm robot the full state is the arm.
    """
    import mujoco
    mobile = bool(mobile) or robot == "go2_z1"
    if robot == "go2_z1":
        from pathlib import Path
        menagerie = Path(__file__).resolve().parents[4] / "third_party" / "mujoco_menagerie"
        model = mujoco.MjModel.from_xml_path(str(menagerie / "unitree_z1" / "z1.xml"))
        joints = tuple(f"joint{i}" for i in range(1, 7))
        limited, low, high = _mjcf_limits(model, joints)
        joints = tuple("z1_" + name for name in joints)
    else:
        if robot == "panda":
            from genedynamics.robots.panda.profile import panda_profile as profile
        elif robot == "xarm7":
            from genedynamics.robots.xarm7.profile import xarm7_profile as profile
        elif robot == "ur5e":
            from genedynamics.robots.ur5e.profile import ur5e_profile as profile
        else:
            raise NotImplementedError(f"{TASK_JOINT_V1} has no arm binding for {robot!r} yet")
        prof = profile()
        joints = tuple(prof.actuated_joints)
        limited, low, high = _mjcf_limits(mujoco.MjModel.from_xml_path(prof.model_path()), joints)
    n = len(joints)
    if n > MAX_ARM_JOINTS:
        raise ValueError(f"{robot} has {n} arm joints; {TASK_JOINT_V1} supports {MAX_ARM_JOINTS}")
    if mobile:
        if (robot, True) not in _COMPOSITE_LAYOUTS:
            raise NotImplementedError(f"{TASK_JOINT_V1} has no mobile layout for {robot!r}")
        layout = _COMPOSITE_LAYOUTS[(robot, True)]
    else:
        layout = dict(arm_qpos_start=0, arm_dof_start=0, qpos_width=n, dof_width=n)
    return dict(robot=robot, mobile=mobile, joints=joints, limited=limited, low=low, high=high,
                qpos_index=np.arange(layout["arm_qpos_start"], layout["arm_qpos_start"] + n),
                dof_index=np.arange(layout["arm_dof_start"], layout["arm_dof_start"] + n),
                qpos_width=layout["qpos_width"], dof_width=layout["dof_width"])


def spec_binding(spec):
    """Arm binding of the robot that executes `spec` (fixed, mobile base or floating base)."""
    return arm_binding(spec.config.robot, bool(getattr(spec.config, "mobile", False)))


def velocity_scale(spec):
    return float(getattr(spec.config, "joint_speed_limit", DECLARED_VELOCITY_SCALE))


def joint_entries(joint_position, joint_velocity, spec):
    """21 entries per frame: normalized angles, normalized velocities, binding mask.

    ``joint_position``/``joint_velocity`` are the executing robot's full public joint
    state (..., qpos_width) and (..., dof_width); the binding selects its n arm
    joints, in base-to-tip order.
    """
    binding = spec_binding(spec)
    n = len(binding["joints"])
    q = np.asarray(joint_position, dtype=np.float64)
    qd = np.asarray(joint_velocity, dtype=np.float64)
    if q.shape[-1] != binding["qpos_width"] or qd.shape[-1] != binding["dof_width"]:
        raise ValueError(f"joint state has {q.shape[-1]}/{qd.shape[-1]} entries, binding of "
                         f"{binding['robot']} expects {binding['qpos_width']}/{binding['dof_width']}")
    q = q[..., binding["qpos_index"]]
    qd = qd[..., binding["dof_index"]]
    angle = np.where(binding["limited"],
                     2.0 * (q - binding["low"]) / (binding["high"] - binding["low"]) - 1.0,
                     np.angle(np.exp(1j * q)) / np.pi)
    out = np.zeros(q.shape[:-1] + (JOINT_ENTRIES,), dtype=np.float32)
    out[..., :n] = angle
    out[..., MAX_ARM_JOINTS:MAX_ARM_JOINTS + n] = qd / velocity_scale(spec)
    out[..., 2 * MAX_ARM_JOINTS:2 * MAX_ARM_JOINTS + n] = 1.0
    return out


def binding_mask(spec):
    mask = np.zeros(MAX_ARM_JOINTS, dtype=np.float32)
    mask[:len(spec_binding(spec)["joints"])] = 1.0
    return mask


def chart_metadata(spec, name=None):
    """Description stored in checkpoints; loading checks name and rule version."""
    name = name or _ACTIVE_CHART
    if name == TASK_V0:
        return dict(name=TASK_V0, version=1, width=TASK_V0_WIDTH, fields=list(PORTABLE_FIELDS),
                    public_chart_version=PUBLIC_CHART_VERSION)
    binding = spec_binding(spec)
    return dict(
        name=TASK_JOINT_V1, version=1, width=CHART_WIDTHS[TASK_JOINT_V1], fields=list(PORTABLE_FIELDS),
        public_chart_version=PUBLIC_CHART_VERSION,
        joint_slots=MAX_ARM_JOINTS, angle_slice=[JOINT_ANGLE_SLICE.start, JOINT_ANGLE_SLICE.stop],
        velocity_slice=[JOINT_VELOCITY_SLICE.start, JOINT_VELOCITY_SLICE.stop],
        mask_slice=[JOINT_MASK_SLICE.start, JOINT_MASK_SLICE.stop],
        angle_rule="finite limits: 2(q-low)/(high-low)-1; otherwise wrapped angle/pi",
        velocity_rule="q_dot / task joint_speed_limit, else declared fixed scale",
        declared_velocity_scale=DECLARED_VELOCITY_SCALE,
        mask_rule="1 for an existing arm joint, 0 for a padded slot; binding constant, never predicted",
        source_robot=binding["robot"], source_mobile=binding["mobile"], source_joints=list(binding["joints"]),
        source_angle_low=binding["low"].tolist(), source_angle_high=binding["high"].tolist(),
        source_velocity_scale=velocity_scale(spec))


def checkpoint_chart(checkpoint):
    """Chart description of a checkpoint; checkpoints without one are task_v0."""
    adapter = checkpoint.get("genedynamics_task_adapter", {}) if isinstance(checkpoint, dict) else {}
    return adapter.get("observation_chart") or dict(name=TASK_V0, version=1, width=TASK_V0_WIDTH)


def require_active_chart(checkpoint):
    """Raise unless the checkpoint was trained on the active chart and rule version."""
    chart = checkpoint_chart(checkpoint)
    if chart.get("name") != _ACTIVE_CHART or int(chart.get("version", 1)) != 1:
        raise ValueError(f"checkpoint observation chart {chart.get('name')!r} differs from the active "
                         f"chart {_ACTIVE_CHART!r}; call set_observation_chart first")
    return chart


def portable_observation(public, spec=None):
    """Flatten the active public chart without method-owned state."""
    batch = np.asarray(public["tcp_position"]).shape[0]
    base = np.concatenate(
        [np.asarray(public[key]).reshape(batch, -1) for key in PORTABLE_FIELDS],
        axis=-1,
    ).astype(np.float32)
    if _ACTIVE_CHART == TASK_V0:
        return base
    if spec is None:
        raise ValueError(f"{_ACTIVE_CHART} needs the task spec to bind arm joints")
    joints = joint_entries(np.asarray(public["joint_position"]).reshape(batch, -1),
                           np.asarray(public["joint_velocity"]).reshape(batch, -1), spec)
    return np.concatenate((base, joints), axis=-1).astype(np.float32)


__all__ = [
    "CHART_WIDTHS",
    "JOINT_MASK_SLICE",
    "LEGACY_TO_PHYSICAL_COLUMNS",
    "PORTABLE_FIELDS",
    "PUBLIC_CHART_VERSION",
    "TASK_JOINT_V1",
    "TASK_V0",
    "active_observation_chart",
    "binding_mask",
    "spec_binding",
    "chart_metadata",
    "chart_width",
    "checkpoint_chart",
    "joint_entries",
    "portable_observation",
    "require_active_chart",
    "set_observation_chart",
]
