# T1 shared-base interface audit

## Verdict

The existing T1 ICDT and FADA actors cannot share a base by swapping checkpoints or assigning `actor.base = fada_policy`. They share a physical 13-D request interface, but not a planner/IDM architecture. A controlled **FADA-base plus ICDT residual** variant is technically plausible after explicit adapter and data changes; it is not implemented or qualified by this audit.

No training, environment reset, rollout, or model-policy evaluation was performed. The only executable probe used synthetic public fields to check observation schemas. Repository code and checkpoint weights were not modified.

## Existing computation paths

- FADA: physical history -> fixed-scale/normalization preprocessing -> learned planner -> six future 56-D observations -> learned IDM -> first 13-D requested action -> task action binding.
- Archived T1 ICDT actor: robot-specific scripted waypoint/feedback controller -> base physical action; public response features and source-bank query -> learned residual transport conditioned on that base -> first 13-D requested action. The response model supports training; it is not an IDM and is not called by this actor's ordinary inference path.

`PublicPlannedObstacleDenseActor` installs `PublicObstaclePathPolicy`. The latter changes xArm7 mode-0 route coordinates using the archived known-body path. It does not install a learned planner or FADA IDM. The audited `instance_01` checkpoint is `public-T1-T2-actual-request-local-transport-v1` (MLP residual), not a Planner-IDM checkpoint or the optional diffusion implementation.

## Interface comparison

| Item | FADA source checkpoint | Archived T1 ICDT instance_01 | Consequence |
|---|---|---|---|
| Base | Learned planner + IDM | Scripted body-specific route and feedback | No common source model today |
| Observation | 30 x 56 history, prior actions, 67-D command | Four 214-D public frames + validity/body/task/context; 871 features | Need separate explicit encoders of the same raw public record |
| Prediction | Six future observations/actions | Ten requested actions; base action repeated ten times | Do not pad a six-step FADA prediction and pretend it is the native ten-step interface |
| Action semantics | Physical shared13 after backend normalization and task binding | Physical shared13 after multiplication by BOUNDS | A common external action seam exists |
| Scaling | Checkpoint IO normalization enabled; backend reverses it before binding | BOUNDS = [.08 x3, .4 x3, 1 x6, 25]; T1 amplitudes = [1.5 x6, 1 x6, 0] | T1 allowed physical bounds agree in intent (.12 m/s, .6 rad/s, log stiffness 1, force 0), but normalized values are not interchangeable |
| Stateful context | FADA public controller memory and planner/IDM history | Base `.phase`, `.integral`, `.reference()`; frame and action caches | A SourceTaskPolicy does not implement the scripted-base state protocol |
| Source conditioning | Source-trained weights; goal/mode/memory | Frozen raw Panda source skill bank, queried by phase and mode | Source access and phase semantics must be declared and aligned |
| Target adaptation | Fit IDM on observed future/action windows; planner frozen | Fit response ensemble and residual policy using source-conditioned objective | New same-data adaptation is required for a fair new experiment |
| Fallback | Task action binding/clipping | Return base when source query distance exceeds 5 | Fallback must return the common FADA base, not the original xArm scripted path |

The checked FADA checkpoint has `normalization.io_enabled = true`. Its physical output must be obtained through the existing backend and task binding, not by treating network outputs as SI actions. Metadata is in `checkpoint_metadata.json`.

## Concrete blockers

1. **Global observation chart conflict (reproduced).** `chart.set_observation_chart` is process-global. ICDT `response.public_frame` calls `portable_observation(public)` without a task spec. With `task_joint_v1` active it raises `task_joint_v1 needs the task spec to bind arm joints`. With `task_v0`, the synthetic frame is correctly 214-D. FADA needs the joint chart. Fix via explicit independent chart builders (or carefully isolated processes), not implicit global switching in a combined actor.
2. **Scripted-base state dependency.** `PublicArmTaskDenseActor.prepare` calls `base.act`, reads `base.phase` and `base.integral`, and obtains its task reference from `base.reference()`. SourceTaskPolicy only provides the FADA action/history path and does not satisfy this protocol. Blindly retaining the original scripted controller for these fields would retain body-specific route information.
3. **Different horizons.** The least intrusive action-residual adapter would repeat the common current physical FADA action for the ICDT ten-step `base_proto`, matching the existing ICDT actor convention. This is a proposed adapter contract, not a verified equivalence to a learned ten-step FADA rollout. Both methods retain their native internal horizons; disclose this method difference.
4. **Data conversion is not already plug-and-play.** The native FADA B-log collector saves TaskTrajectory fields (obs, requested actions, command, previous issued action, source), not the full raw public dictionary. ICDT requires raw joints, references, previous requests, elapsed time, and other public fields. A same-data experiment needs sealed raw public trajectories and separate conversions. Do not infer missing reference or requested-action history from normalized observations. A separate raw backup may exist, but availability was not established by this audit.
5. **Existing shared-trajectory converter also needs a joint-chart fix.** `public_target_trajectory` calls `portable_observation(public)` without passing the task spec, so it also fails under the active joint chart. An existing converter name is not evidence the current 56-D checkpoint can use it unchanged.
6. **Archived ICDT weights are not qualified for a new base.** Their residual input distribution, source conditioning, and training reference were tied to the original controller. Loading those weights on FADA actions would be an out-of-distribution reuse experiment, not a fresh controlled adaptation comparison. Response-model reuse would also require target/domain and budget provenance checks.

## Recommended controlled variant

Define the common initial base as the existing **unadapted FADA planner + source IDM**:

1. Common base only, with no adaptation.
2. Same planner/source IDM initialization, with FADA LoRA adaptation of IDM. Full adaptation may be a secondary control.
3. Same frozen planner/source IDM, with ICDT residual correction after its physical action output. Fit the response model and residual on the same permitted target-data budget.

The shared phase/reference monitor must be defined from permitted public information and used consistently in source-bank construction and target inference. Do not silently use the archived xArm route or its integral state only in the ICDT arm. FADA memory state is a candidate source for an adapter, but semantic compatibility with ICDT phase/context and source queries has not been established.

Keep the raw target transitions, mode split, reset preparation charges, success metric, and evaluation initial conditions shared. Count response fitting and transport optimization in ICDT's compute report. Data budget can be equal while internal models, source conditioning, horizons, and objectives remain method-specific; this is a common-initial-base comparison, not a pure loss-function ablation. Log base/candidate/executed actions and fallback frequency to distinguish an inactive residual from useful adaptation.

**Scope warning:** the existing FADA base is already 0/32 on xArm7, so it is not yet a useful qualified starting point for attributing cross-body gains to a local correction. The previous T1 source reevaluation found Panda nominal 32/32 and Panda shifted 16/32. That makes same-body Panda dynamics adaptation a candidate first controlled experiment, subject to the interface checks below. It would test dynamics adaptation, not establish cross-embodiment superiority. Both Panda-target LoRA and ICDT adaptation would need new target-module fitting; xArm-adapted checkpoints cannot substitute. No new PPO teacher or source retraining is implied by this proposal.

Keeping the existing ICDT scripted path as the common base is not a symmetric drop-in alternative: it has no learned IDM for FADA to adapt and no 56-D future observations (including joints). Turning its waypoints into FADA futures would be a new design/training problem. Feeding future simulator states at deployment would be oracle leakage and is not an acceptable bridge.

## Next implementation gate (not executed)

- Separate observation encoders without global-chart interference; verify current checkpoint encodings are unchanged.
- Define a base action/state adapter with explicit phase/context semantics, deterministic reset, and one state update per control tick.
- Verify adapter-only base actions match original FADA outputs; zero residual and every fallback return the common base, subject only to identical declared task clipping.
- Convert one sealed raw trajectory into both pipelines; verify SI units, request/issued-action distinction, episode boundaries, validity masks, horizons, and accounting.
- Verify no archived xArm path leaks into the ICDT arm and no runtime future/hidden dynamics enters either actor.
- Only after these gates, select a development condition with useful base headroom and request the planned target-module adaptation experiment. Do not launch a new success-rate sweep merely because the interfaces load.

## Evidence locations

All implementation paths below are relative to the repository root:

- `genedynamics/tasks/transfer/controllers/cross_ebdm/obstacle_planned.py:9` — installs the scripted path base.
- `genedynamics/tasks/transfer/controllers/cross_ebdm/arm_dense.py:25` — base state, source query, feature and repeated action preparation; inference/fallback follows.
- `genedynamics/tasks/transfer/controllers/obstacle_path.py:9` — body-specific path binding.
- `genedynamics/solvers/single/cross_ebdm/learning/response.py:41` — raw public frame encoding and chart dependency.
- `genedynamics/solvers/single/cross_ebdm/learning/task_transport.py:47` — base-conditioned residual action generation.
- `genedynamics/solvers/single/cross_ebdm/learning/skill_bank.py:22` — source raw-record/schema and phase-query requirements.
- `genedynamics/solvers/single/fada/learning/source_training.py:185` — FADA SourceTaskPolicy contract.
- `genedynamics/solvers/single/fada/backends/fada_torch.py:72` — normalization and physical action reconstruction.
- `genedynamics/solvers/single/fada/backends/model.py:449` — planner future and IDM execution path.
- `genedynamics/solvers/single/fada/learning/adaptation.py:255` — real-future/action IDM adaptation.
- `genedynamics/solvers/single/fada/learning/task_training.py:104` — shared-target converter's missing chart spec.
- `experiments/fada_native/run_fada_native.py:735` — compressed target trajectory construction.

Audit metadata is retained in checkpoint_metadata.json. Selected outcome evidence is in results_summary/. Full local diagnostics and checkpoint files are not included. This audit adds no new success-rate evidence. The subsequent adapter acceptance is documented in README.md and results_summary/interface_validation.json.
