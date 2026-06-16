# The fair-comparison protocol

Every claim in this repo must clear these. They exist because, in a companion project, plausible
"wins" were repeatedly killed by one of these checks.

1. **Single variable.** The proposed method differs from the TD-MPC2 baseline in exactly one thing.
   Same budget, same optimizer, same eval, same compute.

2. **Report peak AND final.** Peak = best eval (capability ceiling). Final = mean of late evals
   (deployment/stability). They can disagree: a baseline that reaches a high peak then collapses
   makes a method look good on *final* without any capability gain. A real win shows on **both**.

3. **Paired bootstrap CI over seeds.** ≥5 seeds. Report the Δ(method − baseline) with a 95%
   bootstrap CI. "CI excludes 0" is the bar for a win/loss; otherwise it's null. NaN/diverged seeds
   are dropped *and the drop is reported* (never silently averaged in).

4. **Pre-register the gate.** Before fanning out, write down the GO/NO-GO threshold and the metric.
   No moving the goalposts after seeing the numbers.

5. **Mechanism-check before fanout.** A cheap offline test must pass before spending GPU on a full
   sweep. Critically, the mechanism-check must control for what the baseline *already absorbs* — a
   signal that predicts error only because it tracks raw latent displacement is not new information
   (this killed two bets: phase-switching and the first recurring-error test).

6. **Better prediction ≠ better control.** Do not report world-model prediction-quality gains as if
   they were policy gains. The headline metric is **return**, always.

7. **No procedure tricks.** No restart-from-best, no PBT, no per-task hyperparameter tuning, no
   friendly eval. The win must come from the method, not the procedure.

8. **Reproduce-before-cite, read-from-JSON.** Cite only baselines you have reproduced. Every number
   in a writeup is read from a persisted JSON/CSV, never from memory or a log scroll.

9. **Back up immediately.** Checkpoints + result JSONs stream to durable storage as they are made
   (`bench/hf_backup.py`). A destroyed box must never lose a result.
