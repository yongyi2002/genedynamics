# Interface and budget specification: scripted-oracle FADA, T1

Status: **frozen, v1 (2026-11-29)**, after review. Nothing in this document is
implemented yet. It was written before implementation so that the interface and
the budgets are fixed first and are not chosen from test results. Changes after
this point need a new version of this document.

Name of the main baseline: **scripted-oracle FADA, robot-arm task adaptation,
reduced source data scale**. It is not a complete reproduction of the FADA
paper. Known deviations are listed in Section 5.

## 1. Observation charts

Two named, versioned charts. The chart name, not the vector width, decides how
an observation is built and checked.

| Chart | Width | Used by |
|---|---|---|
| `task_v0` | 35 | all existing checkpoints and pipelines (default, unchanged) |
| `task_joint_v1` | 56 | main baseline (history and future both use this chart, as in the paper) |

### 1.1 `task_v0` (existing, unchanged)

| Index | Field | Units |
|---|---|---|
| 0:3 | tcp_position | m |
| 3:12 | tcp_rotation (row-major 3x3) | unitless |
| 12:18 | tcp_twist (linear, angular) | m/s, rad/s |
| 18:24 | measured_wrench (force, torque) | N, N m |
| 24:27 | body_position | m |
| 27:33 | body_twist | m/s, rad/s |
| 33:35 | controller_feedback | as published by the task |

### 1.2 `task_joint_v1` = `task_v0` followed by 21 joint entries

| Index | Field | Rule |
|---|---|---|
| 0:35 | identical to `task_v0` | |
| 35:42 | joint angle, slots 0 to 6 | finite limits: 2 (q - low) / (high - low) - 1; no finite limits: wrapped angle / pi |
| 42:49 | joint velocity, slots 0 to 6 | q_dot / v_scale |
| 49:56 | joint validity mask, slots 0 to 6 | 1 for an existing arm joint, 0 for a padded slot |

Rules:

- Arm joints are taken from the robot binding (`RobotProfile.actuated_joints`)
  in that robot's base-to-tip order and padded to 7 slots. A slot index does not
  mean the same posture or role on two robots; normalization does not align
  them semantically.
- Angle limits are read from the robot MJCF. `v_scale` is the task's declared
  `joint_speed_limit` when present (T1: 2.5 rad/s), otherwise the declared fixed
  scale 2.5 rad/s. Velocities are never scaled by angle limits.
- Padded slots carry 0 in angle and velocity and 0 in the mask.
- The mask is a constant of the robot binding. It is written by the observation
  builder, never receives augmentation noise, and is never taken from a planner
  prediction (Section 1.4).
- The environment already keeps raw joint angles and velocities in its history
  buffer; the `task_joint_v1` history is built from that buffer, so history and
  true future use the executing robot's own joint state (Panda at source, xArm7
  at target).

Bindings at the pinned menagerie commit (all arm joints have finite limits):

| Robot | Joints (slot order) | Angle limits (rad), low / high |
|---|---|---|
| panda | joint1 to joint7 | -2.8973/2.8973, -1.7628/1.7628, -2.8973/2.8973, -3.0718/-0.0698, -2.8973/2.8973, -0.0175/3.7525, -2.8973/2.8973 |
| xarm7 | joint1 to joint7 | -6.2832/6.2832, -2.0590/2.0944, -6.2832/6.2832, -0.1920/3.9270, -6.2832/6.2832, -1.6930/3.1416, -6.2832/6.2832 |
| ur5e | shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3 (slot 6 padded) | -6.2832/6.2832 except elbow -3.1415/3.1415 |
| go2_z1 | z1_joint1 to z1_joint6 (slot 7 padded); limits from the menagerie `unitree_z1/z1.xml` | -2.6180/2.6180, 0.0000/2.9671, -2.8798/0.0000, -1.5184/1.5184, -1.3439/1.3439, -2.7925/2.7925 |

Composite robots expose their whole joint state; the binding selects the arm joints by index and checks
the state width, so base, floating-base and leg coordinates never enter the chart:

- T4 mobile Panda (source): `joint_position` = `joint_velocity` = base_x, base_y, base_yaw, joint1 to
  joint7 (10 entries); the chart uses entries 3 to 9 with the panda limits above.
- Go2+Z1 (T4 target): `joint_position` = floating base (7), 12 leg joints, z1_joint1 to 6 (25 entries);
  `joint_velocity` = floating base (6), 12 leg joints, z1_joint1 to 6 (24 entries); the chart uses
  position entries 19 to 24 and velocity entries 18 to 23.

### 1.3 One builder for every path

A single observation builder, selected by chart name, is used by: teacher data,
DAgger executed trajectories, oracle-shadow futures, target B-logs, target
adaptation windows and deployment history. Fixed-scale preprocessing covers the
chart width (joint entries are already normalized: mean 0, scale 1).

### 1.4 Joint validity mask in planner futures

The model still outputs the full 56-D future. In the shared interface, before
any planner-predicted future is read by the IDM, entries 49:56 are replaced by
the executing robot's binding mask. This applies to every path that feeds a
planner future into the IDM: source training (including the release trainer's
direct planner calls, not only the model's regular forward), target adaptation
if a planner future is used there, and deployment. True futures already carry
the binding mask from the observation builder.

Order: the binding mask is written first, then time-step masking
(augmentation) is applied; a dropped future frame is zeroed as a whole frame.
The joint validity mask (which joints exist) and the time-step drop mask
(which frames are dropped by augmentation) are separate quantities.

The planner is not expected to learn the mask by itself: there is no
observation loss, so nothing would train those entries.

### 1.5 Checkpoint metadata

Every checkpoint stores `observation_chart` with: chart name and version, joint
order of the source robot, the angle and velocity normalization rules, and the
mask rule. Loading checks the chart name and rule version against the active
chart and builds features with the executing robot's binding. A checkpoint
without this field is treated as `task_v0`; its behavior must stay identical.

## 2. Source training budget (T1, one instance)

Logical environments and CPU workers are configured separately.

| Item | Value | Paper or release reference |
|---|---|---|
| Logical environments | 16 by default. 16 and 64 are compared on the same short configuration (throughput, memory, projected total time) and one is frozen before training. 64 collects four times more data, so it is a budget change and is recorded as such, not as a speed optimization | release default 1024 |
| Warmup teacher data | 5 episodes x 16 environments x up to 500 steps = up to 40,000 controls | `warmup_episodes x num_envs x horizon` |
| Warmup validation split | 15 % of teacher trajectories | `val_trajectory_ratio` |
| Warmup updates | 2,000 | `warmup_train_steps` |
| DAgger iterations | 30 | `dagger_iters` |
| Student rollout per iteration | 500 steps x 16 environments = 8,000 controls; 240,000 in total | `rollout_steps_per_iter` |
| Who acts during DAgger | student only, plus exploration noise; no teacher mixing | `execute_expert=False` |
| Exploration noise | Gaussian, standard deviation 0.05 in normalized action space (fraction of each action half-range), added to the executed student action, then clipped to the action bounds | release adds 0.05 x randn in raw action units |
| Oracle-shadow labels | every control step, horizon 6 | strict chunk labels |
| Rollout trajectories kept | 50 %, of which 15 % for validation | `online_rollout_sample_ratio`, `val_trajectory_ratio` |
| Updates per iteration | 1,000 | `train_steps_per_iter` |
| Batch size / optimizer | 4,096; AdamW lr 3e-4, weight decay 1e-2, grad clip 1.0 | release defaults |
| Batch mixing | offline 0.2; online split between executed trajectories and shadow labels 0.5 / 0.5; no suboptimal source | release ratios, suboptimal ratio 0 |
| Planner observation loss | 0 | paper and release |
| Source dynamics | per episode: servo gain U(0.85, 1.15), delay {0, 1}, payload U(0.4, 0.6) kg | task adaptation |

Recorded counts: warmup controls, student controls, shadow branch controls,
kept and validation trajectories, optimizer updates and samples.

Collection and splitting rules:

- "500 steps" is the cumulative number of control steps collected by each
  logical environment in one iteration. When an episode ends early (success or
  failure), the environment is reset with its next episode seed and collection
  continues until the 500 steps are reached. An episode still running at the
  iteration boundary is closed there as a truncated trajectory.
- A training window needs its full 6-step future inside the same episode
  (`TrajectoryWindowDataset` yields len(obs) - 6 windows per trajectory), so
  windows never span two episodes and the last steps of an episode only appear
  as future targets. An oracle-shadow label is kept only when its 6-step branch
  completes; incomplete branches are dropped and counted.
- Training and validation are split by complete episode. A main trajectory and
  every shadow label derived from it belong to the same group, so shared history
  never leaks into validation. The 50 % sub-sampling of rollouts is also done by
  episode.

Augmentation (training batches only). These values are a fixed initial
configuration, not validated settings. They are checked only on development
data and are not tuned on test results.

| Entries | Noise | Note |
|---|---|---|
| tcp_position, body_position | uniform +-1 mm | initial setting |
| tcp_rotation | small rotation: rotation vector with each component uniform +-0.01 rad, applied as R_noise @ R so the matrix stays orthonormal | robot-arm interface adaptation |
| linear velocities | uniform +-0.01 m/s | initial setting |
| angular velocities | uniform +-0.05 rad/s | initial setting |
| forces / torques | uniform +-0.5 N / +-0.05 N m | initial setting |
| controller_feedback | none | published task signal |
| joint angles | uniform +-0.02 rad, converted to normalized units per joint | release dof_pos override 0.02 |
| joint velocities | uniform +-0.4 rad/s, converted to normalized units | release dof_vel override 0.4 |
| joint mask | none | constant binding |
| history / future step masking | 0.2 / 0.2, applied after the binding mask; a dropped frame is zeroed as a whole | release |
| action noise (history and future actions) | uniform +-0.01 in normalized action space, then clipped to the normalized bounds [-1, 1] | release level, normalized space stated explicitly |

Observation and action augmentation use uniform +-amplitude noise, as the
release implementation does (`trainer_batching.py`, `_apply_obs_noise`). The DAgger
exploration noise is a different quantity: a Gaussian standard deviation (0.05)
applied to executed actions during collection. The two are recorded separately.

## 3. Target adaptation and evaluation budget

| Item | Value |
|---|---|
| Target data | reward-free rollouts of the unadapted source student. 30/60/120 s are totals over both modes: at 50 Hz, 750/1,500/3,000 controls per mode, taken as nested prefixes of one collection per mode. Preparation controls and failed episodes count toward the budget. The budget is a hard cap: a reset starts only if its declared preparation bound (Go2+Z1: 50 stance controls; others: 0) plus one policy control still fit, and any remainder is reported as unused. Each nested prefix applies the same rule, so it equals a collection run with that budget |
| Adaptation | LoRA r=8, alpha=16, dropout 0.05, encoder_decoder_qkv; 800 steps, batch 4096, lr 3e-4, weight decay 1e-3, grad clip 0.5; first executed action supervised; full IDM as comparison |
| Labels | the target robot's own executed actions and true future; the frozen planner's predicted future is left as the model outputs it |
| Development evaluation | dev block, 32 episodes per cell, nominal and shifted |
| Final test | a fresh block chosen after the configuration is frozen; the main version is not reselected from test results |

## 4. Variant: shared task-space future (method 1)

History uses `task_joint_v1`; the future uses only the `task_v0` part. This tests
whether restricting the planner's prediction space to the task space helps. It
needs model changes (separate history and future widths) and is done after the
main version.

## 5. Deviations from the paper to disclose

- Scripted task teacher instead of a PPO oracle; no suboptimal data from
  intermediate PPO checkpoints.
- Robot-arm observation chart (task-space entries plus normalized joints)
  instead of humanoid proprioception.
- Reduced source data scale (16 logical environments instead of 1024).
- Exploration and action noise defined in normalized action space.
- Source dynamics ranges and augmentation magnitudes defined for robot-arm
  quantities.

## 6. Decisions recorded at freeze (v1)

- **Q1, joint validity mask:** option (b). The model keeps its 56-D output; the
  shared interface replaces entries 49:56 of every planner future with the
  binding mask before the IDM reads it, on all source-training paths (including
  direct planner calls), target adaptation and deployment (Section 1.4). Not
  relying on the planner to learn the mask, since there is no observation loss.
- **Q2, augmentation:** the magnitudes in Section 2 are a fixed initial
  configuration, not validated values. Uniform +-amplitude for observations and
  actions; small rotation-vector perturbation for orientation; Gaussian sigma
  0.05 for exploration, recorded separately. Checked on development data only.
- **Q3, logical environments:** 16 by default. 16 and 64 are compared on the same
  short configuration and one is frozen before training; choosing 64 is a budget
  change.
- **Splitting and budgets:** train/validation split by complete episode with
  derived shadow labels in the same group; target budgets are totals over both
  modes (750/1,500/3,000 controls per mode); "500 steps" is per logical
  environment per iteration with reset-and-continue (Section 2).
- No further method design changes in this round. Implementation order: shared
  observation builder and checkpoint metadata; verify that old checkpoints behave
  identically and that joint data is correct from collection to deployment; then
  the vectorized sampler, DAgger schedule, augmentation and the timing test.

## 7. Implementation status

Step 1 (shared observation builder, checkpoint metadata, mask override) is
implemented as an opt-in chart; `task_v0` stays the default.

| File | Change |
|---|---|
| `genedynamics/learning/datasets/transfer/chart.py` | named charts, `set_observation_chart`, arm bindings, `joint_entries`, `chart_metadata`, `require_active_chart`; `portable_observation(public, spec)` needs the spec under `task_joint_v1` and raises without it |
| `genedynamics/solvers/single/fada/learning/task_training.py` | `portable_history` builds joint entries from the environment history buffer (invalid frames zero); fixed scales cover the chart width; `released_model_config` adds `future_static_dims` under `task_joint_v1`; checkpoints of that chart must carry `observation_chart` |
| `genedynamics/solvers/single/fada/learning/source_training.py` | `SourceTaskPolicy` checks the checkpoint chart against the active chart; episode saving and shadow futures pass the spec |
| `genedynamics/solvers/single/fada/backends/model.py`, `fada_torch.py` | optional `future_static_dims` (empty by default) and `fix_static_future`, applied to planner futures in `forward` |
| `genedynamics/solvers/single/fada/learning/native_training_passes.py` | the same override on the IDM pass that consumes planner futures, before time-step masking |
| `experiments/fada_native/run_fada_native.py` | `--observation-chart` (default `task_joint_v1`); every collection path passes the spec |

Verification (2026-11-29):

- Legacy behavior: five existing checkpoints (T1 Panda source, T1 xArm7 LoRA,
  T3 xArm7 with the force decoder, T2 Panda source, T4 Go2+Z1 source) were
  replayed for 120 to 200 steps with the pristine HEAD code and with the
  modified code. Executed actions and current observations are bitwise
  identical in all five.
- `task_joint_v1` on a tiny end-to-end run: teacher, DAgger executed, shadow and
  target-log observations are 56-D; stored joint entries match a recomputation
  from the stored public joint state; xArm7 logs use the xArm7 binding (angles
  inside [-1, 1]); the deployment history built from the environment buffer
  equals the direct builder frame by frame on Panda and xArm7, with invalid
  frames all zero; the checkpoint carries `observation_chart` and
  `future_static_dims` 49:56; a `task_v0` checkpoint is refused under
  `task_joint_v1` and vice versa; with a randomly perturbed planner, the planner
  future's mask entries still equal the current frame's mask.

Steps 2 to 4 (2026-11-29): `vector_windows.py` (batched window sampling, equal
to `TaskWindowDataset` field by field on four datasets), `release_source.py`
(release augmentation, per-step shadow collector, episode split) and the
release recipe in `run_fada_native.py`. A tiny end-to-end run (2 logical envs,
2 spawn workers, 100 steps, 2 iterations) passed every stage.

Fixes after review (2026-11-29):

- Seed blocks. Release DAgger seeds use their own block, task block + 4M
  (T1: 25,000,000 onward, plus the instance stride). Job (iteration i, env e)
  owns seeds `base + ((i - 1) * logical_envs + e) * rollout_steps` onward, one
  per episode, and the collector stops if a job would need more. The earlier
  formula reached the selection block at iteration 4 and the T1 test block at
  iteration 7, and repeated seeds across iterations with 64 envs. Teacher
  seeds use a mode offset of 10,000 instead of 100 when a mode needs more than
  100 episodes (64 envs: 160 per mode). At startup the run lists every seed
  interval (teacher, DAgger, selection, source dev, rerank, held-out, target
  logs, target dev, target test), stops if two overlap, and records the plan
  in `invocations.jsonl`.
- CPU collection workers start with `CUDA_VISIBLE_DEVICES` empty, and the
  checkpoint loader (`fada_torch.py`) forks only the CPU generator while it
  builds the model on CPU, so CPU processes create no CUDA context.
- Resume. Each DAgger iteration writes `complete.json` after every other file;
  only that marker marks an iteration as done. An iteration directory without
  it is removed and collected again from the previous iteration's state.

- Collection workers return shadow labels as numpy arrays. Returning torch
  tensors went through torch shared memory, whose manager daemons on macOS
  kept the multiprocessing resource tracker alive, so finished runs never
  exited. Resume check: an iteration interrupted after its checkpoint was
  written is discarded and redone, and the redone checkpoint and training
  state are bitwise identical to the uninterrupted run.

- T4 bindings (above) added 2026-11-29; before that the joint chart refused T4.
  Checks: fixed-arm bindings select the whole state as before; for T1 Panda,
  T1 xArm7, T4 mobile Panda and T4 Go2+Z1 every bound joint sits at the claimed
  index in the real task model with the same limits, and a truncated state is
  refused.

- Target log budget (2026-11-29). The collector used to start a full reset with
  too little budget left and did not record that last preparation (T4: 3025
  actual controls against a 3000 budget, 2975 recorded), and a nested cutoff
  inside a preparation was dropped from the count. Now both follow the rule in
  Section 3; the collector checks its charges against the task's own counters
  (`preparation_control_steps`, `control_steps`) and stops on any mismatch, and
  every budget reports charged, preparation, policy and unused controls with
  charged + unused = budget. On a random-stream test, each nested prefix equals
  a collection with that budget. With no preparation (T1 to T3) the rule is the
  previous one.

Local timing (M4 Max, 4 logical envs, 4 workers, 500 steps, batch 4096,
`timing_test.py`): collection 12 s per iteration; one optimizer update 12.0 s
on CPU (12 threads) and 2.3 s on MPS. Updates dominate: 31,000 updates
(2000 warmup + 30 x 1000) project to about 107 h on CPU and 20 h on MPS for
one instance. Collection grows with the number of logical environments but
stays small next to the updates.

Next: the 16 versus 64 timing test on a CUDA instance, then T1, one instance.
