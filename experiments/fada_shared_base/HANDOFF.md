# FADA baseline and shared-base comparison handoff (2026-12-08)

## Current state

The scripted-oracle FADA implementation remains the available full-system baseline. The revised pipeline and PPO-teacher diagnostics are under `../fada_native/`. The original local T1-T4 runners remain separately available. PPO teacher experiments did not produce a qualified complete-T1 oracle, so their code and partial-task successes must not be reported as a successful PPO-FADA baseline.

The new shared-base interface in this directory has passed bounded local acceptance. No shared-base adaptation training has been performed. The intended next comparison is the same initial FADA planner/source IDM with either IDM LoRA adaptation or a newly fitted ICDT residual. Source training and PPO training are not required for this proposed next pilot.

## Existing outcome evidence

- T1 unified current-environment reevaluation: Panda source nominal FADA 32/32, shifted 16/32; target xArm7 unadapted, 60-second LoRA and full FADA all 0/32 in nominal and shifted conditions. Archived ICDT and its scripted path base both 32/32 on xArm7. The shared path base already saturates success; these outcomes do not isolate transfer-module effectiveness.
- T2-T4 unified reevaluation: each target task/mechanism and unadapted/60-second LoRA/full FADA combination was 0/32. Panda source FADA nominal/shifted: T2 16/16 and 16/16; T3 16/16 and 15/16; T4 16/16 and 0/16. T4 already has a source-arm dynamics weakness.
- Matching ICDT checkpoints for T2/T3/T4 were not available. Missing rows are explicitly null, not zero. Scripted feedback controllers are sanity references, not ICDT.
- All of these are development evaluations with one FADA trained instance, not a locked final-test multi-seed comparison. Only the 60-second adaptation budget was reevaluated for the primary table; 30/120-second results remain historical.

Selected machine-readable summaries are in `results_summary/`. Raw trajectories, logs, training weights and Hector's handoff are intentionally kept outside version control. Reproducing results requires the corresponding existing checkpoints, including the gitignored shared ICDT bundle for the archived comparison.

## Interface acceptance

Panda/xArm7, nominal/shifted, modes 0/1; 40 controls per case (320 in the final acceptance matrix):

- Disabled ICDT correction exactly equals the original FADA physical action, bit for bit.
- Zero native residual and missing-source fallback return that same base action.
- One sealed raw record supplies both native-shaped FADA and ICDT data, with checked request/issued-action alignment and episode boundaries.
- Global observation-chart changes do not affect the bridge encoders.
- Model forward compatibility, reset, duplicate-tick and future-label causality checks pass; no optimizer steps were taken.

This is a controlled interface variant. It retains each method's native internal horizon and source conditioning; it is not a pure loss-function ablation or a faithful humanoid benchmark reproduction. The short development source bank used for acceptance is not adequate to train all task phases. Archived ICDT weights were conditioned on the original path controller and are not qualified for fair reuse on the new FADA base.

## Next bounded experiment, not started

1. Supply source records with adequate phase/mode coverage and collect a common raw target-data budget, counting preparation/failures.
2. Fit only FADA IDM LoRA, and separately the ICDT response/residual modules, using the same permitted target records. Freeze the FADA source planner and use the same initial source IDM.
3. Compare base-only, adapted IDM, and frozen base plus residual on paired development episodes. Report complete-task success, progress/error, actual action corrections and fallback frequency.

A same-Panda dynamics pilot has useful source headroom and can be attempted locally before moving to cross-body conclusions. Runtime is not yet benchmarked; a 60-second interaction budget is not a 60-second training time. No cloud job should be inferred from the presence of setup/orchestration scripts.

## Environment notes

T1 unified checks use the explicit `convex_mesh` box-collision option; the repository default remains analytic. Historical training/adaptation physics were not retroactively changed. T4 uses unit servo gain in its shifted condition (delay 3, payload 0.8 kg), unlike the 0.65 gain used in T2/T3. T4 NumPy matrix warnings were retained in local logs; public/control-rate finite-state assertions passed, and a limited operand probe found finite matching products, which does not establish an exhaustive internal numerical audit.
