> Status (2026-12-08): scripted-oracle runs are available; no qualified full-T1
> PPO teacher was obtained. PPO scripts are diagnostic/opt-in. The separate
> [shared-base interface](../fada_shared_base/HANDOFF.md) passed local acceptance
> but has not undergone target adaptation training. The historical notes below
> describe multiple revisions and variants; use checkpoint fingerprints to identify
> the settings actually used for a result.

# FADA baseline, revised recipe (closer to the FADA paper and release)

`run_fada_native.py` is a revised FADA pipeline that follows the FADA paper
(arXiv 2606.28476, Appendix B.3) and the release code (`baselines/FADA`, commit
290b3a9) more closely than the original local recipe in `experiments/fada_t1`.
The original recipe is unchanged and stays as the "current FADA" comparison row.
Work starts with T1; T2 to T4 use the same entry point (`--task`) once T1 is
validated.

## What changed and why

| Item | Original local recipe | Revised recipe | Reference |
|---|---|---|---|
| Source data | scripted teacher and DAgger on the nominal source mechanism | same teacher (task-adapted oracle); with `--source-dynamics moderate` (default) each teacher and DAgger episode draws servo gain 0.85 to 1.15, delay 0 to 1 step, payload 0.4 to 0.6 kg, disjoint from the target shifted cell; selection and held-out checks stay nominal | reviewer request |
| Source trainer | `TaskPlannerIDMTrainer`: planner and IDM share one batch of teacher and oracle-shadow windows | `NativeRoutedTaskPlannerIDMTrainer` + `sample_native_source_batches`: planner sees teacher windows and oracle-shadow labels only; the IDM also sees the trajectories actually executed during DAgger, failures included | `genedynamics/solvers/single/fada/learning/native_task_training.py` |
| Planner future-observation loss | 0.1 (repository configs) | 0.0; the paper has no such loss; 0.1 kept as an ablation | paper Eq. 4.3; `baselines/FADA/.../planner_idm/config.py` |
| Source checks | closed-loop success on held-out Panda seeds | adds IDM first-action error with the true future, the action gap when the planner future replaces it, and closed-loop success on Panda under the shifted mechanism | stage `validate` |
| Target data | separate collections per budget | one collection per mechanism and mode by the unadapted source student; 30/60/120 s are split evenly between the two modes and taken as per-mode nested prefixes; reset preparation controls and failed episodes count toward the budget | stage `logs` |
| Adaptation optimisation | 1000 steps x batch 64 | `--adapt-preset paper` (default): 800 steps, lr 3e-4, batch 4096; `release`: 100 steps, lr 1e-4, batch 4096. Weight decay 1e-3, grad clip 0.5 and LoRA scope encoder_decoder_qkv are not stated in the paper and use the release defaults | paper Appendix B.3; `finetune_idm_lora.py` |
| Adaptation variants | full and LoRA | LoRA (r=8, alpha=16, dropout=0.05) main, full IDM comparison; first executed action supervised only | paper Sections 4.1, 5.6 |
| Artifact reuse | any existing summary was reused | every stage stores a fingerprint (configuration, seeds, upstream checkpoint hashes) and refuses to reuse a mismatching or unfingerprinted artifact; evaluation is stored per split (`evaluate_dev`, `evaluate_test`); invocations are appended to `invocations.jsonl` | reviewer P1 |
| Device | CPU only | `--device` for source training and adaptation (e.g. `cuda`), `--rollout-device` for inference inside simulation | reviewer P2 |
| Instances | one | `--instance k` offsets every training and collection seed block by k x 10,000,000 and derives the training RNG seed `seed + 1009 k` | reviewer P2 |
| Evaluation seeds | one target block reused by diagnostics | dev block 21500000 (the old target block) for configuration choices; final test block 21970000 (T1) shared by all instances. 21900000 and 21900001 were used by an early smoke run and are not part of the test block | reviewer P2 |

Unchanged on purpose: the scripted public teacher, the 35-D portable task-space
chart, the 67-D public controller memory, the frozen planner during adaptation,
and reward-free, unfiltered target data.

Known gap against the paper: the paper's source data also includes suboptimal
rollouts from 20 intermediate PPO oracle checkpoints (twice the optimal data);
a scripted teacher has no such checkpoints.

## Joint-conditioned interface variant (`--interface joint_conditioned`)

An interface variant, reported separately from the main task-space version.
Implemented in `joint_interface.py`.

- Command = 14 (goal pose + mode) + 53 (public controller memory) + 21 joint
  features = 88 dims. The 21 joint features are 7 angles, 7 velocities and 7
  validity mask bits, with each robot's arm joints in its own base-to-tip order
  and padded to 7 slots. A slot does not mean the same posture or role on two
  robots; normalization does not make the features semantically aligned.
- Angles of joints with finite limits are scaled to [-1, 1] by the MJCF limits
  (all Panda, xArm7 and UR5e arm joints are limited); joints without finite
  limits would use the wrapped angle divided by pi. Velocities are scaled by the
  task's declared `joint_speed_limit` (T1: 2.5 rad/s) or, for tasks without one,
  the pre-declared fixed scale 2.5 rad/s. Never by the angle limits.
- Only the current joint state is used, not the joint history of the paper's
  proprioceptive input. No torques and no limit margins in this version.
- `idm_use_current_command_for_history` is enabled from source training on
  (the release default is False). Without it the IDM ignores the command; with
  it the IDM sees the whole command, including goal and public memory, not only
  the joints. The planner also sees the joints; its predicted future stays the
  35-D task-space chart.
- Teacher windows, DAgger executed trajectories, oracle-shadow labels, target
  B-logs and deployment inference all build the command through the same
  memory and context factories. `genedynamics/solvers/single/fada/learning/source_training.py`
  accepts the 88-D chart through `SHARED_CONTEXT_COMMAND_DIMS` and requires an
  explicit memory factory for it; 14-D and 67-D behavior is unchanged.
- Go2+Z1 is not bound yet: T4 must select the Z1 arm joints through the robot
  binding (no floating base, quaternion or leg joints); Z1 then fills 6 slots
  with the last mask bit at 0. Padding only fixes the input size and is not
  evidence of cross-DOF transfer.
- Risk to check: the frozen Panda planner may rely on Panda joint features and
  shift on xArm7. A later ablation can mask joints for the planner only.

Checked on a tiny run: checkpoint `cmd_dim` 88 with the IDM command flag on;
executed, shadow and target-log commands are all 88-D; xArm7 mask bits are 1
and normalized angles stay inside [-1, 1]; changing only the 21 joint dims
changes the IDM first action (mean 0.055 normalized vs 0.218 for the memory
dims after 40 + 2x40 updates); the original 67-D v3 checkpoint still deploys.

## Checks run on a tiny configuration

- dev and test evaluations land in separate directories with different seeds
  (21500000... and 21970000...).
- Rerunning a stage with a changed setting stops with the differing keys.
- Nested budgets are balanced: 750/750, 1500/1500, 3000/3000 controls per mode.
- Instances 0 and 1 use training seeds 7 and 1016 and start from different weights.
- Teacher and DAgger episodes run under the sampled source mechanisms; the
  nominal source mechanism is restored afterwards.

## Running T1

```bash
cd "/path/to/genedynamics"
JAX_PLATFORMS=cpu .runtime/mac_cpu/venv/bin/python experiments/fada_native/run_fada_native.py --task t1 --run r1 --instance 0 --eval-split dev
```

Add `--device cuda` on a GPU machine. After the configuration is frozen, run
more instances (`--instance 1`, `2`, ...) and evaluate each with
`--stages evaluate --eval-split test`. Comparison rows on the same test seeds:

```bash
JAX_PLATFORMS=cpu .runtime/mac_cpu/venv/bin/python experiments/fada_native/eval_legacy_t1.py --episodes 32
JAX_PLATFORMS=cpu .runtime/mac_cpu/venv/bin/python experiments/icdt_t1/eval_icdt_t1.py --instances instance_01 instance_02 instance_03 instance_04 instance_05 instance_06 instance_07 instance_08 --seed-base 21970000 --output results/_local/icdt_t1/test_summary.json
```

Planned T1 rows: FADA-LoRA (revised, main), FADA-full (revised), current FADA
(original recipe), ICDT, and ICDT path base.

## PPO oracle adapter (T1)

See [PPO_TEACHER.md](PPO_TEACHER.md) for pinned upstream settings, task adaptations,
qualification, intermediate-checkpoint routing and local smoke commands. The default
remains scripted; the PPO adapter is opt-in and rejects unqualified teachers for
formal FADA training. No cloud or formal training is launched by the tests.
