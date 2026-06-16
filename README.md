# wm-bench — a fair benchmark + task-queue for model-based RL abstraction research

A small, honest harness for asking one question rigorously: **does a proposed world-model
abstraction actually beat a faithfully-reproduced TD-MPC2 baseline?**

This is the dedicated infrastructure repo for the "adaptive world-model abstraction" project
(paper B). It is deliberately minimal: a multi-GPU task queue, a fair-comparison protocol, and
mechanism-checks — so the science, not the plumbing, is the work.

## Why this exists
A companion line of work established a **redundancy criterion**: a converged self-predictive
latent (TD-MPC2's SimNorm) is already a value-sufficient abstraction, so most explicit
abstractions are redundant. The open question for paper B is the *constructive* one — find an
intervention that is **not** redundant and beats the baseline. This repo is where those bets are
run, under a protocol designed to stop us fooling ourselves.

## What's here
- `bench/launch.py` — multi-GPU task-queue orchestrator. `SHARD=i/N` splits a job set across
  boxes; `SKIP_DONE=1` avoids redoing finished runs; requeues failures once; writes a status file.
- `bench/aggregate.py` — harvest run CSVs → per-task **peak AND final**, paired bootstrap CI,
  win/null/lose sign. NaN-robust (drops diverged seeds, reports the drop).
- `bench/plot.py` — learning-curve grid + Δpeak/Δfinal summary bars.
- `bench/setup_worker.sh` — proven worker env recipe (jax cuda12 + mujoco_playground, pinned to
  mujoco 3.8.0 with the pure-JAX MJX backend; serial menagerie pre-fetch to avoid the asset race).
- `bench/hf_backup.py` — stream checkpoints/artifacts to HuggingFace (never lose a run again).
- `mechchecks/` — cheap offline pre-fanout gates (phase-structure, recurring-error-beyond-displacement).
- `results/` — the current baseline result (D2: jumpy vs vanilla TD-MPC2) + figures.
- `engine/` — the training driver (`run_benchmark.py` + `src/helios`, TD-MPC2 in JAX/Flax/MJX).

## The current baseline result (D2)
Jumpy (k-step macro world model) vs vanilla TD-MPC2, 6 tasks × 5 seeds × 500k:
temporal abstraction gives **genuine capability gains on contact manipulation**
(Pick +60%, Pick-Orient +161%, CI-separated on peak *and* final), provides only late-training
**stability** on Open-Cabinet, and is **neutral-to-harmful on locomotion** (Hopper breaks). The
macro-model predicts better on *every* task, yet only converts to control on contact-structured
dynamics — "better world model ≠ better controller." See `results/` and `protocol.md`.

## Run
```bash
bash bench/setup_worker.sh                       # on each GPU worker
SHARD=0/2 SEEDS=0,1,2,3,4 TOTAL=500000 \
  python bench/launch.py                         # orchestrate the suite
python bench/aggregate.py && python bench/plot.py
```

See `protocol.md` for the fair-comparison rules every experiment must follow.
