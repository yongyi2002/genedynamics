# FADA baseline on T3 (keyed_insertion_recovery), Panda to xArm7

Same local CPU pipeline as `experiments/fada_t1/`, applied to T3: enter a loaded
jam, withdraw, realign with the keyway, insert, and hold. See
`experiments/fada_t1/README.md` for the protocol, setup and stage descriptions.

**Result in one line.** The source student reaches 32/32 on held-out Panda
seeds, and every FADA cell on xArm7 (no adaptation, full and LoRA IDM
adaptation at 30, 60 and 120 s, nominal and shifted) is 0/32. A public
feedback controller scores 32/32 (nominal) and 30/32 (shifted) on the same
xArm7 cells.

## Layout

| Path | Content |
|---|---|
| `run_fada_t3.py` | Entry point; reuses `experiments/fada_t1/run_fada_t1.py` with T3 hooks |
| `diagnostics/diag_force_deadzone.py` | Replays a checkpoint with and without the force deadzone decoder |
| `diagnostics/diag_stall_phase.py` | Replays a checkpoint and reports the T3 phase where each episode stalls |
| `logs/` | Console logs (`v0_source`, `v1_source`, `v1_xarm7`) |
| `results_summary/` | All `summary.json`, `selected.json`, `reranked.json`, `action_decoder.json` files |

## What differs from T1

| Hook | T1 | T3 |
|---|---|---|
| Task | `T1` | `T3` |
| Teacher | `PublicTeacher`, recipe `upper_clearance`, waypoint index as phase | `PublicTeacher`, default recipe, its behavior memory phase |
| Target reference | `PublicObstacleFeedbackPolicy` | `PublicBiasFeedbackPolicy`, default public specification |
| Action decoder | continuous 13-D | repository `source_gap_off_deadzone` force decoder (see below) |
| Noise bounds (diagnostic only) | `OBSTACLE_BOUNDS` | `task_action_bounds(task)` |
| Seed blocks | `21xxxxxx` | `23xxxxxx` |
| Output | `results/_local/fada_t1/<run>/` | `results/_local/fada_t3/<run>/` |

The 67-D memory context is the repository's `PublicControllerMemory`, which
supports T1 and T3. The T1 known-body memory does not apply, so
`--memory knownbody` is rejected.

### Why the force deadzone decoder is needed

T3's contact runtime switches the z channel from impedance to force control
whenever the force setpoint exceeds 0.01 N (`genedynamics/tasks/transfer/contact.py`,
`hybrid_wrench`). The teacher requests exactly 0 N while withdrawing from the
jam and 5 N while pressing. A regressed student setpoint of 0.3 to 0.45 N
therefore keeps the tool pressed at the jam (z about 0.596 m) even while it
commands about +20 mm/s upward, and the withdraw gate (z > 0.609 m) is never
reached.

The repository's FADA port already provides a policy-owned decoder for contact
tasks, `source_gap_off_deadzone` (`genedynamics/solvers/single/fada/learning/source_training.py`,
`bind_source_action`): setpoints below half the smallest positive teacher force
are decoded as 0 N. Here the teacher support is {0, 5} N, so the threshold is
2.5 N. The decoder is stored in every checkpoint, used during DAgger collection,
and carried through IDM adaptation.

- Run `v0` (no decoder, `--continuous-force`) was stopped after 9 DAgger rounds;
  every selection score from round 2 on was 0/8, all stalled in the withdraw phase.
- Attaching the decoder to the unchanged v0 round 8 weights moved the selection
  score from 0/8 to 4/8 (`diagnostics/diag_force_deadzone.py`).
- Run `v1` reuses v0's teacher data and BC model and reruns DAgger with the decoder.

## Feasibility checks before training (nominal, 8 episodes)

| Scripted policy | Panda | xArm7 |
|---|---|---|
| Panda teacher | 8/8 | 0/8 (7 axial support loss, 1 timeout) |
| `PublicBiasFeedbackPolicy` | 8/8 | 8/8 |

## Results

### Source (Panda), run v1

| Check | Result |
|---|---|
| DAgger selection, pure-student rounds 13 to 24 | 8/8 in 11 of 12 rounds (round 14: 7/8) |
| Rerank, rounds 22 to 24 (16 seeds) | 16/16 each; round 24 chosen |
| Held-out, round 24 (32 seeds) | **32/32** (both modes 100%) |
| Held-out, round 12 (32 seeds) | 32/32 |
| Source check (8 seeds): FADA student / BC only / teacher | 8/8 / 0/8 / 8/8 |

Selection scores before round 12 swung between 0/8 and 8/8 (for example rounds
6 to 11: 1, 8, 4, 1, 8, 4). The selection seeds start from nearly identical
states, and a replay of round 6 showed all eight episodes stopping with the TCP
about 1.2 mm (x) and 2.9 mm (y) from the keyway center. The public alignment
gate (`keyway_alignment` in `genedynamics/tasks/transfer/behavior.py`) requires
the whole projected peg envelope to fit inside the hole with 0.7 mm of
clearance per side, so small shifts decide all or nothing.

### Target (xArm7), 32 episodes per cell

| Policy | nominal | shifted |
|---|---|---|
| Panda teacher (scripted) | 0/32 (17 axial support loss, 15 timeout) | 15/32 |
| Bias feedback controller (scripted) | **32/32** | **30/32** |
| FADA source student, no adaptation | 0/32 | 0/32 |
| FADA full, 30 / 60 / 120 s | 0 / 0 / 0 | 0 / 0 / 0 |
| FADA LoRA, 30 / 60 / 120 s | 0 / 0 / 0 | 0 / 0 / 0 |

Nominal failures are mostly timeouts; LoRA adaptation raises overforce counts
(11, 15 and 15 of 32 at 30, 60 and 120 s). Shifted failures are almost all
timeouts. Source: `results_summary/v1/evaluate/summary.json`.

### Where FADA stalls on xArm7 (nominal, first four selection seeds)

From `diagnostics/diag_stall_phase.py`:

- **Source student:** two mode-0 episodes never establish the jam contact
  (phase 0, tool hovering at z about 0.624 m); one mode-1 episode reaches the
  alignment phase and stops about 5.6 mm from the keyway center, the other
  drifts away (TCP near (0.41, -0.26, 0.70)).
- **Full adaptation, 120 s:** three of four episodes reach the alignment phase
  and stop 2.3 to 10 mm from the keyway center (the gate allows 0.7 mm of
  envelope clearance); one never establishes the jam contact.
- **LoRA adaptation, 120 s:** mode-0 episodes reach the insertion phase and then
  time out or exceed the force limit; mode-1 episodes stop in alignment.

## Limitations

- A local recipe on macOS CPU, not the frozen configuration.
- The force deadzone decoder is the repository's own FADA contact decoder, but
  enabling it is our choice; v0 shows the result without it on the source side.
- No ICDT or task-only run under this same local protocol.
