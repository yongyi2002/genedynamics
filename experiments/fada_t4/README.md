# FADA baseline on T4 (mobile_keyed_insertion_recovery), Panda to Go2+Z1

Same local CPU pipeline as `experiments/fada_t1/`, applied to T4: the keyed
insertion and jam recovery of T3, executed by a floating Go2 quadruped with a
Z1 arm under a host OSQP stance whole-body controller. The Panda source is the
repository's planar mobile proxy (all FADA source training in the repository
uses Panda, `genedynamics/solvers/single/fada/learning/source_training.py`).
See `experiments/fada_t1/README.md` for the protocol and setup and
`experiments/fada_t3/README.md` for the force deadzone decoder.

**Result in one line.** The source student reaches 32/32 on held-out Panda
seeds, and every FADA cell on Go2+Z1 (no adaptation, full and LoRA IDM
adaptation at 30, 60 and 120 s, nominal and shifted) is 0/32, while the public
mating feedback controller scores 32/32 in both cells.

## Layout

| Path | Content |
|---|---|
| `run_fada_t4.py` | Entry point; reuses the T1 pipeline through the T3 hooks |
| `diagnostics/diag_stall_phase.py` | Replays a checkpoint and reports the phase where each episode stalls |
| `logs/` | Console logs (`v0_source`, `v0_target`) |
| `results_summary/` | All `summary.json`, `selected.json`, `reranked.json`, `action_decoder.json` files |

## What differs from T3

| Hook | T3 | T4 |
|---|---|---|
| Target robot | `xarm7` | `go2_z1` |
| Target reference | `PublicBiasFeedbackPolicy` (T3 only) | `PublicMatingFeedbackPolicy` (T3/T4 binding) |
| 67-D memory | `PublicControllerMemory` (T3) | T3 recovery memory via `guide_observation.public_memory` |
| Shifted mechanism | servo gain 0.65, delay 3, payload 0.8 kg | servo gain 1.0, delay 3, payload 0.8 kg (see below) |
| Seed blocks | `23xxxxxx` | `24xxxxxx` |

The teacher (`PublicTeacher`, default recipe) and the force deadzone decoder
(teacher forces {0, 5} N, threshold 2.5 N) are the same as T3.

### Why the shifted cell keeps unit servo gain

With servo gain 0.65, 0.7 or 0.85 (combined with delays of 1 or 3 steps and
payloads of 0.65 or 0.8 kg), Go2+Z1 either fails its floating stance
preparation at reset (`floating reset stance preparation failed: 9`) or both
the scripted teacher and the mating feedback controller end every episode at a
joint limit. With servo gain 1.0, every tested delay and payload resets
normally and the mating feedback controller scores 4/4. The T4 shifted cell
therefore keeps the delay and payload shift of T1/T3 at unit servo gain.

### Effective sample size on Go2+Z1

T4 on Go2+Z1 has `reset_task_noise = 0` (`genedynamics/tasks/transfer/specs.py`);
only 0.002 rad of joint noise is applied. The 32 evaluation episodes are
therefore close to two initial conditions (one per mode) repeated 16 times,
which is why outcomes split in blocks of 16.

## Results

### Source (Panda), run v0

| Check | Result |
|---|---|
| DAgger selection, rounds 1 to 12 | 0, 0, 0, 0, 0, 4, 0, 0, 4, 0, 0, 4 (of 8) |
| DAgger selection, pure-student rounds 13 to 24 | 8, 8, 8, 8, 7, 0, 8, 8, 8, 8, 8, 8 |
| Rerank, rounds 22 to 24 (16 seeds) | 16/16 each; round 24 chosen |
| Held-out, round 24 (32 seeds) | **32/32** (both modes 100%) |
| Held-out, round 12 (32 seeds) | 17/32 (mode 0 94%, mode 1 12%) |
| Source check (8 seeds): FADA student / BC only / teacher | 8/8 / 0/8 (timeout) / 8/8 |

A round 10 replay on Panda showed every episode stopping in the alignment
phase with the TCP about 2.0 mm (x) from the keyway center; the
`keyway_alignment` gate allows 0.7 mm of envelope clearance per side.

### Target (Go2+Z1), 32 episodes per cell

| Policy | nominal | shifted |
|---|---|---|
| Panda teacher (scripted) | 16/32 (16 mode mismatch) | 16/32 (16 mode mismatch) |
| Mating feedback controller (scripted) | **32/32** | **32/32** |
| FADA source student, no adaptation | 0/32 (timeout) | 0/32 (timeout) |
| FADA full, 30 / 60 / 120 s | 0 / 0 / 0 (16 overforce, 16 timeout) | 0 / 0 / 0 (timeout) |
| FADA LoRA, 30 / 60 / 120 s | 0 / 0 / 0 (16 mode mismatch, 16 overforce) | 0 / 0 / 0 (16 overforce, 16 timeout) |

Source: `results_summary/v0/evaluate/summary.json`.

### Where FADA stalls on Go2+Z1 (nominal, one seed per mode)

From `diagnostics/diag_stall_phase.py`:

- **Source student:** passes jam, withdraw and alignment and enters insertion
  by control step 150, then stops with the TCP about 4 mm above the goal height
  (z 0.584 m against 0.580 m; position tolerance 2 mm) until the timeout.
- **Full adaptation, 120 s:** alignment takes much longer (insertion entered
  around step 430), then the episode times out or exceeds the force limit.
- **LoRA adaptation, 120 s:** mode 0 reaches the goal height but its recovery
  path is classified as the wrong mode; mode 1 exceeds the force limit.

Of the four tasks, T4 is the one where FADA gets furthest on the target body,
but no adapted variant completes the final seating.

## Limitations

- A local recipe on macOS CPU, not the frozen configuration.
- The shifted cell differs from T1/T3 (unit servo gain), for the reason above.
- About two distinct initial conditions per cell on Go2+Z1.
- No ICDT or task-only run under this same local protocol.
