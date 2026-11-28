# FADA baseline on T2 (guided_contact_alignment), Panda to xArm7

Same local CPU pipeline as `experiments/fada_t1/`, applied to T2: establish
loaded contact on a dual-channel guide, follow the requested channel (mode 0
x-first, mode 1 y-first) with bounded contact loss, and complete the terminal
route. See `experiments/fada_t1/README.md` for the protocol and setup.

**Result in one line.** The source student reaches 32/32 on held-out Panda
seeds, and every FADA cell on xArm7 (no adaptation, full and LoRA IDM
adaptation at 30, 60 and 120 s, nominal and shifted) is 0/32. The best public
scripted controller scores 16/32 on xArm7 nominal and 0/32 on xArm7 shifted.

## Layout

| Path | Content |
|---|---|
| `run_fada_t2.py` | Entry point; reuses the T1 pipeline through the T3 hooks |
| `diagnostics/diag_overforce.py` | Replays a checkpoint alone and reports phase, forces, end pose and last command |
| `logs/` | Console logs (`v0_source`, `v0_target`) |
| `results_summary/` | All `summary.json`, `selected.json`, `reranked.json`, `action_decoder.json` files |

## What differs from T3

| Hook | T3 | T2 |
|---|---|---|
| Teacher | `PublicTeacher` default recipe | `PublicGuideFeedbackPolicy` (wrapped as `GuideTeacher`) |
| Target reference | `PublicBiasFeedbackPolicy` | `PublicGuideWrenchProjectionPolicy` |
| 67-D memory | `PublicControllerMemory` (T3) | `GuidePublicMemory` via `guide_observation.public_memory` |
| Action decoder | force deadzone (teacher forces {0, 5} N) | none: the guide teacher always requests 5 N |
| Seed blocks | `23xxxxxx` | `22xxxxxx` |

`PublicTeacher` has no T2 recipe that succeeds on Panda (0/8 in a feasibility
check: timeouts and overforce). `PublicGuideFeedbackPolicy` runs the same
`GuidePublicMemory` that forms the command chart, so its phase is exposed as
`memory.phase` for oracle-shadow DAgger. Its action is returned as a single
13-D row so teacher and student actions can be mixed.

### Target reference selection

Every public T2 controller class in `genedynamics/tasks/transfer/controllers/`
that could be constructed was run for 4 nominal episodes on xArm7. None scored
4/4; the best scored 2/4 (`PublicGuideWrenchProjectionPolicy`,
`PublicGuideWrenchSchedulePolicy`, `PublicPostOutletLiftGuideContactPolicy`,
`PublicBoundedUnloadingPostOutletLiftGuideContactPolicy`). The first of these
is the reference here. On Panda the guide teacher, lift-route, corridor and
completion controllers all score 4/4.

### What "overforce" means on T2

T2 ends an episode as `overforce` when the lateral (tangential) contact force
exceeds `lateral_force_limit = 10 N` (`genedynamics/tasks/transfer/contact.py`,
status 9), not when the normal force reaches the 25 N `force_limit`.

## Results

### Source (Panda), run v0

Teacher bank: 23 of 24 training episodes succeed (1 guide contact loss);
failed episodes are excluded from training.

| Check | Result |
|---|---|
| DAgger selection, rounds 1 to 12 | 0, 0, 0, 0, 5, 0, 8, 5, 4, 6, 5, 4 (of 8) |
| DAgger selection, pure-student rounds 13 to 24 | 7, 7, then 8/8 in rounds 15 to 24 |
| Rerank, rounds 22 to 24 (16 seeds) | 16/16 each; round 24 chosen |
| Held-out, round 24 (32 seeds) | **32/32** (both modes 100%) |
| Held-out, round 12 (32 seeds) | 17/32 (mode 0 100%, mode 1 6%) |
| Source check (8 seeds): FADA student / BC only / teacher | 8/8 / 0/8 (lateral overforce) / 8/8 |

Early pure-student failures on Panda were lateral overforce: the student
followed the channel slightly off center and rubbed the wall (round 3 replay:
lateral peaks of 8 to 10 N in public observations).

### Target (xArm7), 32 episodes per cell

| Policy | nominal | shifted |
|---|---|---|
| Panda guide teacher (scripted) | 0/32 (all lateral overforce) | 0/32 (31 timeout) |
| Guide wrench projection controller (scripted) | **16/32** (16 lateral overforce) | 0/32 (all timeout) |
| FADA source student, no adaptation | 0/32 | 0/32 |
| FADA full, 30 / 60 / 120 s | 0 / 0 / 0 | 0 / 0 / 0 |
| FADA LoRA, 30 / 60 / 120 s | 0 / 0 / 0 | 0 / 0 / 0 |

All 224 nominal FADA episodes end in lateral overforce; shifted FADA failures
are lateral overforce with a few timeouts. No method tested succeeds on the
shifted cell, so only the nominal cell separates FADA from a scripted
controller. Source: `results_summary/v0/evaluate/summary.json`.

### Where FADA fails on xArm7 (nominal, first four selection seeds)

From `diagnostics/diag_overforce.py`, for the source student and the 120 s
full and LoRA adaptations: every episode ends in lateral overforce with the
TCP at x = 0.377 to 0.387 m, a few millimeters past the channel entrance
(x about 0.38 m), while the last command is still about +12 to +21 mm/s along
x. On Panda the same source student finishes at x about 0.46 m. The student
keeps commanding forward motion along the channel, the tool barely advances,
and the lateral force builds up until the 10 N limit ends the episode.

## Limitations

- A local recipe on macOS CPU, not the frozen configuration.
- The teacher and the xArm7 reference are our choices among the repository's
  public T2 controllers; the frozen T2 FADA configuration used a repaired source
  checkpoint and a target-specific corridor memory that are not used here.
- No ICDT or task-only run under this same local protocol.
