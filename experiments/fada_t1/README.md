# FADA baseline on T1 (obstacle_transfer), Panda to xArm7

A local, CPU-only run of the FADA baseline on task T1 (`dual_route_carry`:
carry the rigidly attached L-shaped object around the upper or lateral route,
clear the obstacle, settle at the goal pose). The source robot is Panda; the
target robot is xArm7.

**Scope.** This is not the frozen recipe under `configs/`. It reuses the
repository's FADA building blocks (Planner-IDM model, two-pass trainer,
oracle-shadow DAgger, reward-free B-log records, IDM adapter) and wires them
into one self-contained pipeline. Only T1 was run. Nothing outside
`experiments/fada_t1/` was modified.

## Layout

| Path | Content |
|---|---|
| `run_fada_t1.py` | The pipeline: teacher, bc, dagger, heldout, source, logs, adapt, evaluate. Task hooks (results root, reference controller, action decoder) are replaced by `experiments/fada_t3/run_fada_t3.py` |
| `visualize.py` | GIF replays and TCP path plots for saved episodes |
| `diagnostics/` | Failure analysis scripts used for the xArm7 results below |
| `mac_cpu/` | macOS arm64 CPU environment setup and a smoke test |
| `logs/` | Console logs of every run (`.log.txt`) |
| `results_summary/` | All `summary.json`, `selected.json` and `reranked.json` files |

Checkpoints, B-logs and episode files (about 4.6 GB) are not committed. Runs
write them to `results/_local/fada_t1/<run>/`, which is gitignored.

## Setup (macOS, CPU)

```bash
bash experiments/fada_t1/mac_cpu/setup_env.sh        # venv at .runtime/mac_cpu/venv
bash experiments/fada_t1/mac_cpu/fetch_menagerie.sh  # sparse menagerie at the pinned commit
git clone --filter=blob:none https://github.com/LeCAR-Lab/FADA.git baselines/FADA
git -C baselines/FADA checkout 290b3a9c5c0ebe2e9851b61350617544be05e9bc
```

Always run with `JAX_PLATFORMS=cpu`. One control step costs about 2 ms on an
M-series CPU. The repository's own evaluation scripts pin a specific CUDA GPU
and are not used here.

## Protocol

- **Seeds.** Disjoint blocks per purpose: teacher 21000000, teacher_val
  21100000, dagger 21200000, source_eval 21300000, B-logs 21400000,
  target_eval 21500000, selection 21600000, held-out 21700000, rerank 21800000.
  The held-out block is never used for any choice.
- **Source model selection.** Each DAgger round is scored on 8 selection
  seeds; the top 3 are reranked on 16 rerank seeds; the winner is reported on
  32 held-out seeds.
- **Target mechanisms.** `nominal` = servo gain 1.0, delay 0, payload 0.5 kg.
  `shifted` = servo gain 0.65, delay 3 steps, payload 0.8 kg.
- **Adaptation.** The planner is frozen; the IDM is fine-tuned (full or LoRA)
  on reward-free xArm7 B-logs collected by the frozen source student, with
  budgets of 30, 60 and 120 s of target data.
- **References.** The scripted Panda teacher run on xArm7, and xArm7's own
  scripted feedback controller (`obstacle_feedback`).

## Runs

| Run | Change | Command (prefix `JAX_PLATFORMS=cpu .runtime/mac_cpu/venv/bin/python experiments/fada_t1/run_fada_t1.py`) |
|---|---|---|
| v0 | defaults, 14-D command context | `--run v0` |
| v1 | 12 DAgger rounds, planner observation loss | `--run v1 --dagger-rounds 12 --dagger-updates 2000 --planner-obs-loss-coef 0.1` |
| v2 | 67-D controller memory context | `--run v2 --context memory --dagger-rounds 12 --dagger-episodes-per-round 8 --dagger-updates 2000 --planner-obs-loss-coef 0.1` |
| v3 | v2 plus 12 pure-student rounds (beta = 0), rerank, held-out | `--run v3 --continue-from v2 --continue-rounds 12 --stages teacher,bc,dagger,heldout,source --dagger-rounds 24 --dagger-anneal-rounds 12 --dagger-episodes-per-round 8 --dagger-updates 2000 --context memory --planner-obs-loss-coef 0.1 --heldout-also 12`, then `--run v3 --stages logs,adapt,evaluate --dagger-rounds 24 --dagger-anneal-rounds 12 --context memory --planner-obs-loss-coef 0.1`, then `--run v3 --stages evaluate --dagger-rounds 24 --context memory --planner-obs-loss-coef 0.1 --eval-episodes 32 --eval-tag _32` |
| v3kb | v3 source with the repository's known-body memory (`obstacle_body_memory`) | `--run v3kb --continue-from v3 --continue-rounds 24 --stages dagger,logs,adapt,evaluate --dagger-rounds 24 --context memory --memory knownbody --planner-obs-loss-coef 0.1 --eval-episodes 32` |
| v3noise | v3 source, exploration noise in B-log collection (diagnostic only) | `--run v3noise --continue-from v3 --continue-rounds 24 --stages dagger,logs,adapt,evaluate --dagger-rounds 24 --context memory --planner-obs-loss-coef 0.1 --blog-noise 0.1 --blog-noise-hold 10 --eval-episodes 32` |

## Results

### Source (Panda)

| Run | Source check (8 seeds) | Held-out (32 seeds) |
|---|---|---|
| v0 | 0/8 | n/a |
| v1 | 0/8 | n/a |
| v2 (round 12) | 4/8 | 11/32 (upper route 25%, lateral route 44%) |
| v3 (round 24) | 8/8 | **32/32** (both routes 100%) |

The scripted teacher scores 8/8 on Panda. The v3 source student therefore
qualifies, so the target results below are not caused by an untrained source
model.

### Target (xArm7), 32 episodes per cell

| Policy | v3 nominal | v3 shifted | v3kb nominal | v3kb shifted | v3noise nominal | v3noise shifted |
|---|---|---|---|---|---|---|
| Panda teacher (scripted) | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| xArm7 feedback controller (scripted) | 16/32 | 16/32 | 16/32 | 16/32 | 16/32 | 16/32 |
| FADA source student, no adaptation | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| FADA full / LoRA, 30 s | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| FADA full / LoRA, 60 s | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| FADA full / LoRA, 120 s | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |

Every FADA cell (both adapters, all budgets) is 0/32 and every failure is a
timeout. The feedback controller's 16/32 comes entirely from the lateral route:
on the upper route it fails every episode (speed limit under nominal, timeout
under shifted). Source: `results_summary/v3/evaluate_32/summary.json`,
`results_summary/v3kb/evaluate/summary.json`,
`results_summary/v3noise/evaluate/summary.json`.

## Failure analysis (xArm7, lateral route)

The lateral route has identical waypoints on Panda and xArm7, so it isolates
tracking from route geometry. Scripts are in `diagnostics/`.

1. **Where it stops.** FADA stalls in phase 1, about 2 cm from waypoint 1 and
   23 to 24 cm from the goal. The phase gate needs 12 mm, so the episode times
   out. The scripted Panda teacher plateaus at about 1.5 cm on xArm7.
   (`diag_xarm7.py`)
2. **The planner asks to move.** At the stall, the frozen planner predicts
   4 to 9 mm of progress per 0.12 s toward the waypoint, while the robot moves
   0 to 0.3 mm. There is no contact and no action saturation.
   (`diag_planner.py`)
3. **The IDM under-commands.** Near the stall, FADA's IDM commands about 12 to
   15 mm/s. The feedback controller commands about 69 mm/s at maximum
   stiffness, with its reference leading the TCP by about 6 cm.
   (`diag_action.py`)
4. **More coverage does not fix it.** With B-log exploration noise (v3noise),
   near-stall samples with commanded speed above 50 mm/s rose from 11 to 362.
   The adapted IDM's commands grew to 24 to 27 mm/s, but their component toward
   the waypoint stayed near zero (-1.6 mm/s full, +0.6 mm/s LoRA), and success
   stayed 0/32.
5. **Known-body memory does not fix it.** Replacing the generic memory with
   the repository's xArm7 known-body memory (v3kb) also gives 0/32 everywhere.
   (`diag_kb.py`)

**Interpretation (inferred, not directly tested).** Closing the last 2 cm on
xArm7 needs a sustained, directed push, which the feedback controller gets
from its integral term. An IDM that conditions on a 0.12 s horizon and is
adapted from reward-free on-policy or randomly perturbed data does not learn
that push.

## Consistency with earlier results

The historical formal table in
`docs/development/icdt-cold-start/historical_summary.csv` also reports FADA at
0 on `dual_route_carry`. That table uses a different protocol and unequal
budgets, so its other rows are not directly comparable with the numbers here.

## Limitations

- A local recipe on macOS CPU, not the frozen configuration.
- T1 only; T2 to T4 were not run.
- No ICDT or task-only run under this same local protocol, so this directory
  does not by itself support a comparison against those methods.
