# T1 PPO oracle adapter

This is a MuJoCo/PyTorch **port of the pinned FADA PPO recipe**, not an unmodified
Holosoma/Isaac run and not a reproduction of the humanoid benchmark. Our T1 is the
robot-arm task; upstream `loco/t1` names a humanoid robot. Existing scripted-oracle
runs remain the default and are retained for comparison.

## Provenance and scope

Compared against LeCAR-Lab/FADA commit
`290b3a9c5c0ebe2e9851b61350617544be05e9bc` in `baselines/FADA`:

- `src/holosoma/holosoma/config_values/algo.py`: `ppo_deploy`.
- `src/holosoma/holosoma/config_values/loco/t1/experiment.py`: oracle experiment.
- `src/holosoma/holosoma/agents/ppo/ppo.py`: PPO update and rollout handling.
- `src/holosoma/holosoma/agents/modules/ppo_modules.py`: Gaussian actor.
- `src/holosoma/holosoma/fada/planner_idm/config.py`: source batch ratios.
- `src/holosoma/holosoma/fada/planner_idm/offline_data_utils.py`: the pinned
  checkpoint selector is called directly (reward-aware, logspace fallback).

| Component | Implementation |
| --- | --- |
| Actor/critic | Separate 512/256/128 ELU networks, learned Gaussian standard deviation initialized to 0.8 |
| PPO update | 8 epochs, 4 minibatches, clip 0.2, gamma 0.99, GAE lambda 0.95, entropy 0.01, value weight 1 |
| Optimization | Separate AdamW, initial lr 1e-5, weight decay 0.001, gradient clip 1, adaptive KL target 0.01 |
| Collection | 24 steps/environment/update; sampled Gaussian actions retain their pre-clipping log probabilities |
| Normalization | No empirical running normalization; explicit physical feature scales |
| Simulator adaptation | CPU MuJoCo environments, batched policy inference; environment stepping currently sequential |
| Task inputs | Source Panda proprioception, TCP/reference/goal state, previous action, remaining-time equivalent, mode and route phase; source simulator gain/delay/payload privileged to the oracle only |
| Task reward | 20 × reduction in active-waypoint distance − 0.01/step + 2/waypoint + 10/success − 5/terminal failure − 0.001 × mean squared normalized action |
| Reset/horizon adaptation | Reset at episode start, not random episode age; observed finite horizon is terminal (no timeout value bootstrap); ordinary rollout cuts bootstrap |
| Task action adapter | Gaussian over 12 active coordinates; clamp and map to physical bounds; fixed force coordinate stays zero |
| Source data scale | Configurable smaller environment budget, explicitly distinct from upstream 1024 environments |

Route metadata comes from `PublicTeacher.route`; the PPO learner never calls its
`act`, uses scripted actions, BC initialization, or target-robot transitions.
Reward shaping, privileged observations and the qualification threshold are our
task adaptations, not claims about the original paper's exact arm setup.

## Teacher and FADA data path

1. PPO stores initial, intermediate and final checkpoints plus a SHA-256 manifest.
   Reward-aware checkpoint selection uses completed-episode returns (last 100);
   before any episode finishes, selection falls back to upstream logspace logic.
2. The final checkpoint must pass source qualification: at least 32 fresh episodes,
   evenly split between modes, at least 90% successful **and mode-matched** in each
   mode under the configured source dynamics. This is a development gate, not a
   statistical claim about final performance.
3. Final PPO generates optimal source data and every DAgger shadow label. Target
   scripted reference evaluation remains separate; PPO cannot control xArm7.
4. Intermediate PPO checkpoints generate suboptimal executed trajectories. The
   final oracle relabels every state with a 6-step simulator shadow branch.
5. Planner suboptimal batches contain oracle shadows; IDM sees both executed
   suboptimal futures/actions and oracle shadows. Warmup suboptimal fraction is
   0.75; mixed-stage fraction is 0.375; real/expert split is 0.5. Existing native
   two-pass updates, task-joint chart and target LoRA adaptation remain in place.
6. Configuration fingerprints include oracle hash, checkpoint identities,
   qualification and budgets. Source PPO reset seeds reserve [100M,190M), source
   qualification [190M,200M); normal FADA split overlap checks still apply.

PPO collection is sequential on CPU at present, even when `--device cuda` batches
network work on GPU. `--envs` is not a CPU-worker count. Do not extrapolate the old
FADA DAgger worker benchmark to PPO, or promise a runtime before AWS benchmarking.
Training starts in a new empty output directory; continuation explicitly uses
`--resume RUN/resume.pt`. See the recovery section below. Inference `model_N.pt`
files remain compatible with the FADA interface.

## Commands (not automatically launched)

Run from repository root using the project's Python environment. A bounded local
PPO smoke, **not** a qualified teacher:

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu python experiments/fada_native/ppo_teacher.py \
  --output /tmp/t1-ppo-smoke --envs 2 --steps 260 --iterations 2 \
  --epochs 1 --minibatches 2 --save-interval 1
```

For a trained final checkpoint, run source qualification first:

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu python experiments/fada_native/ppo_teacher.py \
  --qualify /path/to/oracle/model_FINAL.pt --eval-episodes 32
```

Then the existing FADA runner accepts:

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu python experiments/fada_native/run_fada_native.py \
  --task t1 --run ppo_oracle_t1 --teacher-kind ppo \
  --oracle-checkpoint /path/to/oracle/model_FINAL.pt \
  --logical-envs 64 --source-recipe release --stages all
```

This last command is a future training example, **not executed**. Freeze budgets,
benchmark and review source competence before spending on the full run.
`--oracle-smoke` allows bounded `teacher,suboptimal` collection only; it cannot
bypass qualification to train a formal FADA baseline.

## Local validation

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu python experiments/fada_native/test_ppo_teacher.py
```

The tests cover actual PPO optimization across terminal/reset boundaries, GAE,
checkpoint reload, qualification rejection, isolated shadow branches, upstream
batch semantics, serial/spawn parity, FADA warmup/mixed updates, deployed checkpoint
reload, and subsequent student DAgger collection. Untrained failed trajectories
are used only as tensor fixtures in the update test, never declared successful
source demonstrations. The small PPO run is not expected to solve T1.

Validation completed locally on 2026-12-06:

- 5 new integration tests passed (including two spawned collection workers).
- 24 existing native protocol/source parity/task training tests passed.
- CLI `teacher,suboptimal` smoke completed for both modes: 64 executed suboptimal
  controls, 384 shadow controls, 64 valid labels, zero dropped labels.
- Two PPO updates covered 1,040 controls and two terminal episodes. This tiny
  untrained teacher had zero successful episodes; qualification correctly rejects
  it. This verifies wiring, not convergence or baseline performance.
- No AWS instance was started and no formal training was launched.

On this Mac the sandbox prevented spawned OpenMP shared-memory initialization;
rerunning the same local tests outside that sandbox passed. Cloud CUDA behavior
and wall-clock throughput remain untested.


## Exact continuation (added 2026-12-06)

`--iterations` always means the **total target number of PPO updates**, not the
number of additional updates. With 16 environments × 24 steps/update:

```bash
# First stage: 521 updates = 200,064 cumulative environment steps.
# Example only: not launched as part of implementation/validation.
PYTHONPATH=. JAX_PLATFORMS=cpu python experiments/fada_native/ppo_teacher.py \
  --output results/_local/fada_native/ppo_t1_stage1 \
  --envs 16 --iterations 521 --device cuda --save-interval 100

# Later: extend the SAME run to 1,303 updates = 500,352 cumulative steps.
# Environment count, PPO settings, device and thread count inherit from the journal.
PYTHONPATH=. JAX_PLATFORMS=cpu python experiments/fada_native/ppo_teacher.py \
  --resume results/_local/fada_native/ppo_t1_stage1/resume.pt \
  --iterations 1303
```

This adds 782 updates (300,288 environment steps). It does not train another
500,352 steps. To recover an interrupted run without extending its budget, supply
its original total `--iterations` value.

- `model_N.pt` remains an inference/optimizer checkpoint for teacher evaluation
  and FADA's intermediate-checkpoint selector. It is **not** a full recovery file.
- `resume.pt` is the latest committed full state: actor/critic and optimizers
  (including current adaptive learning rates), update/control/episode counters,
  Python/NumPy/PyTorch CPU and CUDA RNGs, reset-seed cursor, current episode returns,
  recent reward history, each environment's integration/controller/history state,
  oracle mode/route/phase and the exact next policy input.
- Saving uses temporary files, fsync and atomic rename. The recovery journal is the
  commit point. It references verified inference checkpoint hashes and the exact
  committed metrics prefix. A crash between saves resumes at the last committed
  update; later uncommitted metrics are discarded and those updates are replayed.
  In-progress rollout/minibatch work is not independently checkpointed.
- Ctrl-C/SIGTERM requests a clean stop **after the current PPO update**, writes a
  complete recovery state and leaves the run incomplete unless its budget ended.
  Wait for the safe-stop message. SIGKILL/power failure can only recover the last
  already-written journal. Save interval 100 bounds lost work to roughly 100 updates;
  use a shorter interval if desired, at the cost of more disk I/O.
- A file lock rejects two trainers writing the same run simultaneously. Configuration
  changes other than increasing total iterations are rejected. Code/runtime/device/
  thread settings and checkpoint/committed-log integrity are validated before writes.
- The code/runtime check is deliberately strict; CPU→CUDA or version/code changes
  are not silently treated as exact continuation. CUDA RNG restoration is implemented,
  but bitwise CUDA continuation has **not** been tested on AWS. Exact parity was
  verified locally on CPU with the same runtime. Different GPU kernels/hardware may
  not be bitwise deterministic even with restored RNG state.
- Move/copy the **entire run directory**, not just `resume.pt`, when relocating it.
  Existing pre-resume benchmark checkpoints have no journal and cannot be exactly
  resumed. They remain usable for inference; no full recovery state is fabricated.
- The latest `resume.pt` is overwritten atomically; historical lightweight model
  checkpoints remain. Full environment histories can make `resume.pt` much larger
  than an inference checkpoint. The earlier AWS speed benchmark predates this extra
  periodic recovery-save I/O.

Validation command:

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu python experiments/fada_native/test_ppo_resume.py
```

Four local tests passed: completed-budget extension; interrupted-update recovery
including a partial metrics line; mismatch/checksum/locking guards and inference
compatibility; real subprocess SIGTERM followed by CLI continuation. Continuous and
resumed CPU runs matched exactly for model/optimizer tensors, environment state,
RNGs and counters; metric values matched excluding wall-clock time. The resumed
trajectory crossed episode termination/reset boundaries. No AWS or formal training
was started for this change.

## Pose reward comparison (2026-12-06)

The legacy 200,064-control run showed partial learning at 100k followed by
regression. `legacy_v1` remains the default reward; `--reward-version pose_v2`
selects a separate experiment, never silently changes an existing checkpoint.
Inference checkpoints without a reward-version field remain loadable. Exact
resume across changed source code remains prohibited by the runtime fingerprint.

Pose v2 keeps position-progress, step cost, waypoint/success bonuses and action
cost unchanged, adds `-0.02 * clip(distance_to_current_waypoint / 0.05, 0, 5)`
and `-0.01 * clip(orientation_error_rad / 0.3, 0, 3)`, and increases terminal
failure cost from 5 to 20. Both dense terms are costs, so parking just outside a
waypoint is not paid a proximity bonus. These are declared task-specific reward
choices, not parameters from the humanoid paper. PPO architecture, optimization,
Gaussian exploration, action interface, success tolerances and source dynamics
remain unchanged. All reward components are logged separately.

Local validation checks direction/overshoot/orientation/success and exact legacy
reward equality; two source examples verify scripted success ranks above staying
still under both undiscounted and gamma=.99 discounted return. Pose-v2 exact CPU
resume and reward-version mismatch rejection are tested. Passing these checks
means the experiment is runnable, not that PPO is guaranteed to learn.

`cloud_ppo_pose.py --root RUN` first checks exact CUDA continuation for pose v2,
then starts from seed 7 with 16 environments, evaluates at 50,304 / 100,224 /
150,144 / 200,064 controls, and stops at that comparison cap. It retains the best
development checkpoint. Per-mode regression in success, sequential waypoints,
or within-route progress stops the run early. Route progress is waypoint index
plus clipped fractional progress toward the active waypoint (segment length is
fixed from the route/start); it is a diagnostic, not a changed success criterion.
Development uses the same 32 source seeds as the legacy run for paired comparison;
qualification and final task test seeds are not used to select reward parameters.
The new main-training cap plus prior main training is 400,128 controls; CUDA/local
validation overhead is recorded separately in the launch budget ledger and must
also be considered before future extensions. No FADA training is launched.

## Official sampler alignment and full T1 recipe (2026-12-06)

`ppo_t1_official_arm_v1.json` records the full T1 recipe: original PPO core
hyperparameters, 16 environments, 12 learned actions, `legacy_v1` arm reward,
`minibatch_order=official_reuse`, and `box_collision_mode=convex_mesh`.
The execution budget is deliberately unset; this file is a recorded recipe,
not an automatically executed CLI configuration. No formal run is launched.

The pinned upstream `RolloutStorage.mini_batch_generator` shuffles once per
update and reuses that permutation for all epochs. The previous port reshuffled
per epoch. This was an unintentional implementation deviation, not evidence of
the cause of failed learning. The default `legacy_reshuffle` preserves old
behavior; the official recipe must explicitly select `--minibatch-order
 official_reuse`. Divisibility is checked, rather than silently discarding samples.
Use `--box-collision-mode convex_mesh` explicitly for the corrected scene.

Both choices are saved in checkpoints. Qualification and the cloud evaluation
function inherit the saved collision mode; old checkpoints without the field
retain `analytic`. Exact continuation rejects sampler/collision changes, and
still rejects changed source/runtime hashes. Compatibility does not mean that
an old journal can be silently resumed across this code edit. Existing inference
weights remain readable; historical runs keep their original provenance.

The earlier 1024-environment reference is the planner/IDM configuration, not a
verified PPO run count. The checked upstream training config defaults to 4096
unless overridden. Our smaller scale remains an explicit deviation.

Local validation:
`PYTHONPATH=. JAX_PLATFORMS=cpu python experiments/fada_native/test_ppo_official_sampler.py`
checks permutation semantics, real reset-boundary continuation, setting-change
rejection and consistent collision mode in qualification/cloud evaluation.
The legacy PPO update was also compared with the pre-edit source: parameters,
optimizer state, metrics and RNG state match bitwise.

Recent first-waypoint, translation-only, fixed-stiffness and orientation-feedback
experiments are diagnostics only and are NOT part of this full T1 recipe.
