# Initial hidden-protein sensitivity

This experiment changes the assumed initial proteins in the six-dimensional
mRNA–protein model and refits the original SDE. The observed mRNA data and all
training settings are shared. The five starts are `(0,0,0)`, `(0.5,0.5,0.5)`,
`(1,1,1)`, `(0.1,0.5,1)` and `(0.25,0.1,0.25)`, with seeds 1–3: fifteen fits.

The true initial proteins were drawn from U(0,0.1). Neither their samples nor
the archive's separate `y0` are supplied to training. Equal positive starts
can partly compensate through common scaling of proteins, `k` and `beta_p`;
the unequal condition also changes relative levels. Prediction quality and
biological parameter identification must be interpreted separately.

## Fixed recipe

Adam LR 0.05, 800 updates, no scheduler/clipping; all eight parameters learned,
including scalar state-proportional diffusion. Training starts from the 200
observed mRNA particles repeated five times, with the selected three protein
coordinates appended. The training loss uses the original five identical RBF
kernels and a pooled-training bandwidth. Euler/adjoint step is 0.001 in solver
time, with physical time divided by 10. Explicit Brownian seeds pair conditions.

Forecasts start at physical time 0 with the selected hidden start and end at 10.
Interpolation is evaluated at exact times 0.5, 1.5, ..., 8.5. Predictions have 200
particles and are scored only in the three observed coordinates. No hidden
last-snapshot state or held-out checkpoint selection is used.

Evaluation MMD² uses one RBF kernel and the median squared distance between
distinct target particles. W₂ is the square root of exact squared-Euclidean OT
cost (POT). Interpolation means are formed within each fit before computing SD
across fits. All prediction clouds, parameters and failures are retained.

## Rusty: pilot, control, remaining fits

Run commands from the repository root after pulling the approved source.
The existing `$HOME/venvs/snapmmd-drift-cuda/bin/python` environment is reused;
override `SNAPMMD_PYTHON` if needed. Each fit gets one H100 and 8 GB; full fits
have a two-hour limit. No script submits another job automatically.

First submit only the 20-update timing pilot (at most 10 GPU-minutes):

```bash
sbatch --time=00:10:00 --export=ALL,SNAPMMD_EPOCHS=20 reproduction/fit/latent_initialization/rusty_gpu.sbatch
```

Its output is under
`/mnt/ceph/users/$USER/snapmmd-runs/latent-init-pilot-gpu/<pilot-job-id>/zero_s1/`.
Inspect `summary.json`: multiply `median_epoch_seconds_after_5_warmup` by 800
for an initial full-fit estimate, leaving time for startup/evaluation. A pilot
is not scientific evidence. If the estimate approaches/exceeds two hours,
revise the resource plan before the full jobs.

Then submit only the full zero/seed 1 control (the script's default array ID 0):

```bash
sbatch --export=ALL,SNAPMMD_EPOCHS=800 reproduction/fit/latent_initialization/rusty_gpu.sbatch
```

After it completes, replace the job-ID placeholder and audit it:

```bash
snapmmd_runs="/mnt/ceph/users/$USER/snapmmd-runs/latent-init-full-gpu"
snapmmd_control_job=REPLACE_WITH_CONTROL_JOB_ID
snapmmd_control="$snapmmd_runs/$snapmmd_control_job/zero_s1"
"$HOME/venvs/snapmmd-drift-cuda/bin/python" reproduction/fit/latent_initialization/collect.py \
  --runs "$snapmmd_runs/$snapmmd_control_job" --control-check \
  --output "$snapmmd_runs/control-audit-$snapmmd_control_job"
```

The audit re-scores saved clouds and checks original initialization, history,
data/configuration, full/observed projections and parameter units. The control
must complete 800 updates and have both forecast errors within 2x the original
ten-fit means. Otherwise inspect it before proceeding; do not tune to the test
scores. This is a discrepancy screen, not a statistical equivalence test.

The ten original protein forecast scores used by this check are bundled in
`reference_forecasts.csv`, so a fresh checkout does not need the generated,
Git-ignored `reproduction/results/scores.csv`. These are its unchanged
`Ours`/`ReprProtein`/`forecast` rows (source SHA256
`5017e53b03baca6bad7f9a9dfd4b6ed358b0ebeb44d9641313d98556dec44a4f`).
The original means are MMD² 0.005285239248661788 and W₂ 0.23074338462372698.
If a previous audit failed after creating its output directory, preserve that
directory and retry with a new `--output` path, for example a `-v3` suffix.

The saved-cloud audit computes squared Euclidean distances directly with
`scipy.spatial.distance.cdist`, then solves the same exact POT transport problem.
This avoids the norm/matrix-product expansion, which produced inconsistent
distances on a Rusty login node. Saved metrics must still agree at the original
tolerances. Training files and their source checks are unchanged, so existing
checkpoints remain compatible. The audit records its metric implementation,
library versions and source hash, and prints any per-fit failure details.

After that check passes, submit the remaining fourteen fits, at most two at once:

```bash
sbatch --array=1-14%2 \
  --export=ALL,SNAPMMD_EPOCHS=800,SNAPMMD_CONTROL_DIR="$snapmmd_control" \
  reproduction/fit/latent_initialization/rusty_gpu.sbatch
```

Each remaining task independently verifies the completed control and unchanged
training source before training. IDs 0–4 use seed 1, 5–9 seed 2, 10–14 seed 3;
within each block the order is zero/equal_05/equal_10/unequal/unequal_small.
Together the separate control and remaining arrays give fifteen fits.

## Collect and inspect

```bash
sacct -j REPLACE_WITH_JOB_ID --format=JobID%24,State,Elapsed,ExitCode
tail -n 20 slurm-latent-init-REPLACE_WITH_JOB_ID_*.out
```

After completion, replace the second ID and combine both full-job directories:

```bash
snapmmd_remaining_job=REPLACE_WITH_REMAINING_JOB_ID
"$HOME/venvs/snapmmd-drift-cuda/bin/python" reproduction/fit/latent_initialization/collect.py \
  --runs "$snapmmd_runs/$snapmmd_control_job" "$snapmmd_runs/$snapmmd_remaining_job" \
  --output "$snapmmd_runs/summary-$snapmmd_control_job-$snapmmd_remaining_job"
```

Collection performs no simulation/training. It rejects duplicates, pilots,
changed settings and overwritten output destinations. It writes per-time
scores, per-fit averages, paired differences, parameters, latent-scale diagnostics, population-SD
summaries and a hashed audit manifest. Missing/failed fits and per-fit audit errors remain explicit;
use `--allow-incomplete` for a partial report. Condition-level means are withheld
until all three fits succeed; individual successful scores remain available.

Every run contains an initial checkpoint, latest checkpoint, checkpoints every
100 updates, configuration/provenance, history, parameter estimates, final
post-update loss, observed/full prediction clouds and metrics. Failures retain
the current checkpoint and last returned trajectory. Output paths must be new;
there is no automatic resume or overwrite. Small-epoch runs are labeled pilots.

Local verification (small numerical checks, not full training):

```bash
python reproduction/fit/latent_initialization/test_invariants.py
```
