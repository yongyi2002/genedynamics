> Current handoff (2026-12-08): see [shared-base status](fada_shared_base/HANDOFF.md)
> for unified reevaluations, missing controls, and the validated experimental
> interface. Historical tables below do not isolate transfer-module effects.

# Local FADA baseline, four tasks

A local macOS CPU rebuild of the FADA baseline (frozen Planner, IDM adaptation
from reward-free target B-logs) on the four transfer tasks. Each task directory
holds its entry point, logs, result summaries, diagnostics and a README.

| Task | Directory | Target body |
|---|---|---|
| T1 obstacle_transfer (dual_route_carry) | `fada_t1/` | xArm7 |
| T2 guided_contact_alignment | `fada_t2/` | xArm7 |
| T3 keyed_insertion_recovery | `fada_t3/` | xArm7 |
| T4 mobile_keyed_insertion_recovery | `fada_t4/` | Go2+Z1 |

## Summary

Every source student is first qualified on Panda: 24 DAgger rounds (12 with a
teacher mixture annealed to 0, then 12 pure-student rounds), top-3 rerank on
16 seeds, and a report on 32 held-out seeds never used for any choice. The
target evaluation runs 32 episodes per cell; FADA cells are the source student
without adaptation and full or LoRA IDM adaptation on 30, 60 and 120 s of
target data, under a nominal and a shifted mechanism.

| Task | Panda held-out (source) | FADA on target, all 14 cells | Best public scripted controller on target (nominal / shifted) |
|---|---|---|---|
| T1 | 32/32 | 0/32 | 16/32 / 16/32 |
| T2 | 32/32 | 0/32 | 16/32 / 0/32 |
| T3 | 32/32 | 0/32 | 32/32 / 30/32 |
| T4 | 32/32 | 0/32 | 32/32 / 32/32 |

In every task the qualified source student fails on the target body at a
precision or force gate rather than far from the goal:

- T1: stalls about 2 cm from a waypoint whose gate is 12 mm.
- T2: barely advances past the channel entrance and exceeds the 10 N lateral force limit.
- T3: stalls in alignment several millimeters from the keyway (0.7 mm envelope clearance).
- T4: reaches insertion and stops about 4 mm above the goal height (2 mm tolerance).

## ICDT under the same protocol (T1 only)

Hector's archived T1 ICDT actors (`ours_gated_v2`, 8 instances) were run with
the same xArm7 seeds, cells and episode count (`icdt_t1/`): every instance is
32/32 in both cells, against 0/32 for FADA. The ICDT base path controller
alone (no learned residual) is also 32/32, so this T1 success comparison cannot isolate the contribution of learned transport. ICDT for T2 to T4
was not available.

## Caveats

- This is a local recipe, not the frozen configuration under `configs/`.
- T3 and T4 use the repository's `source_gap_off_deadzone` force decoder (see `fada_t3/README.md`).
- T4's shifted cell keeps unit servo gain, and T4 on Go2+Z1 has about two distinct initial conditions per cell (see `fada_t4/README.md`).
- T2's shifted cell is failed by every tested method, so it does not separate FADA from scripted control.
- ICDT was run under this protocol for T1 only; no task_only policies were available.
