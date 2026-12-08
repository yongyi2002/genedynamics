# Experimental T1 shared FADA base interface

This opt-in experimental package does not change the existing FADA workflow or Hector's controller classes. It is a controlled-interface variant, not an original-paper reproduction or a trained ICDT result.

## Implemented

- `SharedBaseActor`: the existing source FADA checkpoint supplies the base action. It uses explicit 56-D public history, the native FADA backend/normalization, and the original physical action binding.
- Correction disabled: no transport or source-bank call and no normalized action roundtrip. Output is the original base action.
- Correction enabled: an explicitly attached transport receives native ICDT-shaped arguments. Its ten-step base proposal repeats the current physical FADA action; the six-step FADA planner is unchanged. The first candidate action is bound to the same T1 action limits.
- Zero correction, missing source support, or excessive source distance: return the same base action. Coordinates unchanged by transport retain their exact physical base value, avoiding roundtrip drift.
- Shared public phase/integral/reference: FADA's `PublicControllerMemory` and robot-independent `obstacle_routes`. The archived xArm path controller is not used.
- Reset and repeated-call handling: explicitly reset both environment and actor at episode boundaries; each actor updates at most once per tick. Skipped ticks or changed observations within an already cached tick are rejected. Batch size is one.
- Explicit observation encoders: no dependency on, or mutation of, the global observation-chart switch.

## Shared data

`RawT1Record` is a new, explicitly versioned record, because the existing repository target-record schema does not accept Panda as a T1 target. It accepts Panda/xArm7 public fixed-arm data only, requested physical shared13 commands, and strict nonprivileged metadata. It stores N+1 observations for N controls and validates causal timestamps, request receipts, rotations, fresh reset, and task action limits. Raw arrays are copied and read-only; save/load verifies a content digest.

- `fada_data(record)` returns a native `TaskTrajectory`, usable with `TaskWindowDataset` (history 30, future 6), including issued-action history and the public 67-D command.
- `icdt_data(record)` returns native-shaped response features, ten-step normalized requests, and public response labels, plus the same raw-record digest.
- Same raw controls do not mean the same number of windows: 40 controls give 35 FADA windows and 31 ICDT windows because the native horizons differ. Do not silently pad a six-step future into a ten-step one.
- `SharedSourceBank` builds source query data from explicitly marked Panda training-source records with the same public phase observer. Missing phase/mode support safely falls back to the common base.
- The runtime actor diagnostic includes the base, candidate, executed action, reason, and native-shaped transport batch, including the common public task reference. No target future is accepted by `act`; true future values occur only in offline training labels.

The interface records in the local validation output folder are development test prefixes, not an adaptation dataset or a complete source skill bank. In particular, these short prefixes do not qualify all source phases. Any future training must use appropriately covered source records and a frozen common target-data budget, with reset preparation and collection costs recorded in a separate receipt. This package does not collect a 60-second training budget or claim equal training compute.

## Basic use

With the genedynamics repository on `PYTHONPATH`:

```python
from bridge import SharedBaseActor, RawT1Record, fada_data, icdt_data

# task must be T1, Panda or xArm7, history_len=30; reset to a cold episode first.
actor = SharedBaseActor(source_checkpoint, task, mode=0)
action = actor.act(task.observe())
# Call task.step(action), then actor.act on the next tick.
# For a new episode: task.reset(..., modes=[0]); actor.reset().

record = RawT1Record.load(record_directory)
fada_trajectory = fada_data(record)
icdt_windows = icdt_data(record)
assert fada_trajectory.source.endswith(icdt_windows['raw_digest'])
```

Enabling correction requires `correction_enabled=True`, a transport model, a `SharedSourceBank` with matching response schema, and explicit `transport_binding` containing this package's `PROTOCOL` and a role (`interface_test_only` or `adapted_shared_base`). This opt-in identifies the intended adapter contract; it does not certify that arbitrary supplied weights were fairly trained. Production adaptation provenance and source/target budget qualification remain future work. The correction mode is chosen at construction; do not toggle it midway through an episode.

## Local acceptance command

Run from the repository root with the project Python environment:

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu python experiments/fada_shared_base/validate.py \
  --source-checkpoint /path/to/existing/source.pt \
  --output results/_local/fada_shared_base/interface_validation
```

The source checkpoint must be supplied explicitly; no weights are distributed in this package. It uses development seeds 21870000–21870007, not the reserved final-test block. Outputs go to the requested output directory. The checked-in `results_summary/` contains the original small acceptance summary; raw trajectories and weights are excluded. An existing sealed record must match exactly on rerun; a mismatch is rejected rather than overwritten.

## Acceptance results

Eight 40-control prefixes: Panda/xArm7 x nominal/shifted x mode 0/1.

- Disabled bridge versus original `SourceTaskPolicy`: 320/320 physical actions bitwise equal; maximum absolute difference 0.
- Active global chart alternates during bridge use; outputs and data remain unchanged.
- Cold-reset replay and duplicate-tick behavior pass; skipped ticks and inconsistent duplicate observations are rejected.
- 280 FADA windows and 248 ICDT response windows derive from the same eight sealed records. Native ICDT conversion parity is exact, FADA observation parity is exact, and request/issued-action alignment and episode boundaries pass.
- Actual FADA IDM and native response-model forward passes accept the resulting tensors. These are forward-only compatibility checks, not optimization or performance evaluation.
- A newly initialized native task-residual model (zero final layer, radius 0.025) returns exact base actions in all eight first-frame fixtures. Missing-source fallback also returns exact base actions.
- A deterministic nonlearned one-coordinate residual fixture changes only the intended coordinate; repeated calls do not apply it twice.
- Perturbing a future observation changes the corresponding training label but not earlier FADA/ICDT inputs. Private metadata/arrays and inconsistent request receipts are rejected.
- Original source checkpoint is unchanged. No optimizer, backward pass, training checkpoint, or AWS job is created.

The first nonzero-coordinate test exposed roundtrip changes on untouched coordinates. `bridge.py` now preserves those coordinates explicitly; the failing log is retained, and final acceptance passes. Reruns exercised the same prefixes; the 320 count describes the final acceptance matrix, not all historical diagnostic process work.

## Not established

No trained shared-base ICDT policy, adaptation improvement, full-episode controller qualification, statistical comparison, or cross-embodiment claim is established. The source bank in this validation is deliberately small and only tests the interface. Do not reuse archived path-conditioned ICDT weights as a fair new common-base comparison.
