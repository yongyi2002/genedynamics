> Historical archived-actor comparison. Current unified reevaluation summaries
> and the shared-base interface status are in
> [the handoff](../fada_shared_base/HANDOFF.md). These results do not establish
> superiority of the transfer module independently of its path controller.

# ICDT on T1 under the local FADA protocol

Hector's archived T1 ICDT actors (`ours_gated_v2`, Panda to xArm7,
`instance_01` to `instance_08`) evaluated with exactly the target protocol of
`experiments/fada_t1`: xArm7, nominal and shifted mechanisms, target_eval seeds
21500000 to 21500031, modes alternating 0/1, 32 episodes per cell.

## Inputs

The checkpoint handoff `icdt-obstacle-checkpoints-20261129` (from Hector) is
extracted, unmodified, at `results/_shared/icdt-obstacle-checkpoints-20261129/`
(gitignored). All 61 files match its `SHA256SUMS`, and the handoff's own
`check_icdt_checkpoints.py --all` loads all 8 instances (16 actors) on CPU.
The bundle covers T1 only and contains no task_only policies.

`eval_icdt_t1.py` builds each actor as the handoff helper does
(`PublicPlannedObstacleDenseActor` with the residual transport policy, the
Panda source bank and the archived `known_body_path`), rebasing source-episode
paths in memory only.

## Results (xArm7, 32 episodes per cell)

| Policy | nominal | shifted |
|---|---|---|
| ICDT `ours_gated_v2`, each of instance_01 to instance_08 | **32/32** | **32/32** |
| ICDT base path controller alone (no learned residual) | 32/32 | 32/32 |
| FADA, best of 7 variants (`experiments/fada_t1`) | 0/32 | 0/32 |
| xArm7 obstacle feedback controller (`experiments/fada_t1`) | 16/32 | 16/32 |

Every ICDT episode used the learned residual (zero fallback controls).
Source: `results_summary/summary.json` and `results_summary/eval.log.txt`.

## Interpretation

- Under the same seeds, cells and episode count, ICDT solves T1 on xArm7 in
  every cell where FADA fails.
- The ICDT actor's base controller is `PublicObstaclePathPolicy` driven by
  `known_body_path`, a route parameterized for xArm7. That base controller
  alone also scores 32/32, including route 0, where the generic xArm7 feedback
  controller fails. On T1 the decisive ingredient is therefore the
  target-aware base path; the learned residual neither adds nor removes
  successes. This matches the cold-start README's note that T1 base-task
  success is nearly saturated.
- The two methods do not receive the same information: ICDT uses public xArm7
  route geometry, FADA uses only its Panda-trained policy plus reward-free
  xArm7 rollouts. FADA with Hector's known-body memory (run `v3kb`, which gives
  the IDM the xArm7 route phase) still scores 0/32.

## Limitations

- T1 only; the handoff has no T2 to T4 actors and no task_only policies.
- The checkpoints were trained by Hector under his protocol; only the evaluation
  here is local.
- T1 does not separate the learned transport from its base controller; a task
  where the base controller fails is needed to measure the learned part.
