# veros-control
## Storto offline experiment: step 1

This worktree (`codex/storto-offline-flux`, based on `cb9cb1e`) is independent
of the surface-control research checkout. No learned flux term is added yet.
The existing global setup now records the following 2-D fields in its standard
NetCDF averages (sampling/output frequencies are unchanged):

| Fields | Meaning / units |
| --- | --- |
| `qns_era5`, `qns_restoring` | Wet-masked, pre-ice-gate non-solar heat components, W m-2; positive warms |
| `qns_restoring_applied`, `qns_applied` | Post-gate restoring and total non-solar heat flux, W m-2 |
| `salt_flux_era5`, `salt_flux_restoring` | Wet-masked, pre-gate virtual salt flux components, model salinity units times m s-1; positive salinifies |
| `salt_flux_restoring_applied`, `salt_flux_applied` | Post-gate restoring and total virtual salt flux |
| `freshwater_era5` | Pre-gate net freshwater input, m s-1; positive freshens |
| `qsw_era5`, `qsw_applied` | Shortwave boundary flux before/after gating, W m-2; kept separate from non-solar heat |
| `surface_flux_mask` | Wet mask times ice gate; its average is the admitted time fraction |

With corrected evaporation sign, freshwater input is precipitation + ERA5
signed evaporation; the uncorrected-sign option retains its existing behavior.
The ice gate admits warm water (> -1.8 C) or positive total non-solar heat flux.
It gates heat, salt and penetrating shortwave together, as before.
`qsw_applied` is zero when the shortwave source is disabled. It denotes the
boundary flux supplied to the penetration profile, not a measured column
integral of heat absorption.

For instantaneous fields, the budget checks are
`qns_applied = (qns_era5 + qns_restoring) * surface_flux_mask` and the analogous
salt expression. For time averages, use averages of the masked products;
a product of averages does not close the budget when the gate varies.
ERA5 predictors must not use `forc_temp_surface` or `forc_salt_surface`, which
include restoring. Applied restoring fields provide the masked teacher targets.
These diagnostics describe boundary forcing only, not the existing plugin's
separate NN tendencies; the teacher run must use `baseline_model=True`.

Validation:

```sh
python veros_control/training/test_surface_flux_diagnostics.py
```

The tests compare every original forcing-kernel output exactly against the
base commit across restoring, evaporation-sign and shortwave options; check
budgets, land/ice gating, signs, zero-forcing reset and heat-flux units; and write
and read all diagnostic fields through the actual Veros NetCDF averages writer.
They use a small CPU grid, not a full global integration.

Step 2 still needs the continuous teacher-run configuration, initialization
checks (including the research checkout's halo fix), chronological targets and
forcing, and hourly accumulation for daily training examples. This branch does
not yet copy those uncommitted research changes or launch a reference run.

## Storto offline experiment: step 2

`veros_control/offline/teacher.py` runs a continuous, no-NN teacher with the
existing 40 W m-2 K-1 temperature and 6.37e-6 m s-1 salinity restoring
coefficients. Both restoring terms remain active, and evaporation uses its
corrected CDS sign. It uses processed monthly GLORYS and chronological ERA5
from the supplied assets directory. No atmospheric years are looped.

GLORYS is loaded *during* model setup, before Veros calculates density,
enthalpy and buoyancy-frequency fields. All time slots and cyclic halos are
initialized consistently, including pressure from GLORYS SSH. The preflight
checks wet-cell finiteness, grid agreement, halo equality, initialized density
and SSH. GLORYS monthly means are treated as first-of-month states (matching
the processed file timestamps), interpolated between successive months on
the 360-day model calendar. ERA5 Gregorian months retain the existing mapping
to 30 model days; leap years and following-year forcing are validated by the
sequence reader. Missing files and incompatible timestamps fail explicitly.

The recorder samples the pre-step state and the fluxes used by that step at
hourly left endpoints. A sample is accumulated only after its ocean step
succeeds. `daily.nc` contains daily means of SST, SSS, SSH, MLD, integrated
heat/salt content, wind stresses, individual uncorrected ERA5 heat components,
precipitation/evaporation, all step-1 flux diagnostics and GLORYS targets.
SST and MLD daily ranges are also recorded. Target SST/SSS are **audit fields,
not NN inputs**. Daily applied restoring means are saved separately; centered
two-day training labels and train/validation splits belong to the next stage.

MLD is currently a layer-center, 0.01 kg m-3 potential-density threshold
relative to the level nearest 10 m. This is a declared adaptation, not an
exact copy of NEMO's integrated positive-N2 implementation. Heat/salt content
uses model tracer conventions; no asymmetric GLORYS TEOS conversion is made.

Example, from this worktree with its dependencies and GPU environment:

```sh
python veros_control/offline/teacher.py --assets /path/to/processed/assets \
  --output /path/to/new/run --start-year 2000 --hours 17
python veros_control/offline/teacher.py --assets /path/to/processed/assets \
  --output /path/to/new/run --start-year 2000 --hours 48 --resume
```

`--hours` is the total elapsed model duration, not additional hours. The
checkpoint includes every ocean-state array (including halos and transient
fields) and partial-day sums/extrema in generation directories selected by
`checkpoint.json`. Monthly checkpoints retain the current and preceding generation. The runner rejects incompatible variable schemas or
mismatched ocean/recorder/output clocks. Use checkpoints from this runner;
standard Veros restart files are not interchangeable. Uncheckpointed daily records are truncated and recomputed on recovery; output
older than the checkpoint is rejected.

The short GPU validation script is `experiments/storto_step2/preflight.slurm`:
48 uninterrupted hours versus a restart at hour 17, comparing daily fields
and final surface state. Fast local checks:

```sh
python veros_control/offline/test_daily.py
python veros_control/training/test_surface_flux_diagnostics.py
python veros_control/setup/global_1deg_control/test_era5_sequence.py
```

No network training or long reference-dataset generation is part of step 2.

Step-2 validation completed on one H200 (job 92937): both 48-hour January
2000 teacher integrations remained finite, all hourly flux budgets passed,
and the hour-17 restart passed daily-output and prognostic-state comparisons
at rtol=atol=1e-10. Initialization rho matched a fresh EOS evaluation exactly;
SSH and cyclic halos passed their checks. Job 92936 exposed small differences
with the native restart path; the dedicated complete-state checkpoint fixed
that comparison. Results are in `experiments/storto_step2/job_92937/validation.json`.
The local recorder, chronological-forcing and step-1 suites passed (9 tests).
This validates a short January run, not multiyear stability or exact reproduction
of Storto's original predictor implementation.


### Storto step 3: continuous reference dataset

`experiments/storto_dataset/submit.py` audits inputs, snapshots the isolated
source with SHA-256 hashes, submits one sequential GPU job per model year
(2000–2020), and queues a CPU dataset build after the final successful year.
All jobs carry forward the complete ocean state; year boundaries do not
reinitialize from GLORYS. Monthly checkpoints permit restarting within a year.
Use `teacher.py --resume --hours TOTAL_HOURS` with the run's source snapshot
for recovery. Failed yearly jobs invalidate dependent jobs; resubmit those
only after the failed year has completed successfully.

ERA5 follows actual years, with corrected evaporation. Restoring remains on
and there is no neural correction. GLORYS hours-since-1950 and days-since-month
encodings are both decoded and validated against the expected monthly anchor.
Three GLORYS files are unavailable: November 2015, May 2016, August 2020.
As explicitly agreed, these surface target anchors are linearly interpolated
between their adjacent available months. Other missing files still fail.
Examples overlapping October–November 2015, April–May 2016, or July–August 2020
are excluded. The resulting trajectory can retain effects beyond those intervals.
No original GLORYS file is modified.

`offline/dataset.py` creates an indexed dataset (`examples.csv` referencing
`daily.nc`) rather than duplicating the daily fields. Each selected day yields
one example per wet surface cell. Sampling is every five model days; labels
average the applied restoring flux over that day and the following day.
Inputs are 16 daily ocean/uncorrected-atmospheric fields plus longitude sine
and cosine, latitude, and seasonal sine/cosine. GLORYS targets, restoring terms,
masked totals, and the flux gate are excluded from predictors. Heat and salt
labels remain separate, permitting heat-only fitting in the next step.

Year 2000 is discarded. Training uses 2003–2016; validation uses 2001–2002
and 2017–2018; testing uses 2019–2020. After gap exclusions this gives 984,
288, and 132 sampled days respectively. Input and target normalization uses
training examples only, equal weight per wet cell, and is saved in
`normalization.json`. Cell areas are retained for subsequent weighted metrics.
The finalizer requires exactly 7560 consecutive daily records before writing
normalization. It does not train a neural network.

Checks: `offline/test_inputs.py` validates timestamp decoding and approved-gap
boundaries. `offline/test_dataset.py` checks splits/exclusions, streaming
statistics, held-out normalization leakage, and recovery after daily output
has advanced beyond the last published checkpoint. Step-2 GPU restart parity
remains the physical validation; full multiyear stability is assessed by the run.

### Storto step 4: small offline heat-flux preflight

`offline/subset.py` and `offline/fit.py` test the offline learning pipeline
while the teacher dataset is being generated. These run as scripts, so they
do not import or modify the surface-control plugin's model. The first target
is the two-day mean applied non-solar **heat flux** correction in W m-2;
salinity remains a predictor, not a second output in this preflight.

The MLP has three 256-neuron ReLU hidden layers and a linear scalar output,
following the architecture described by Storto et al. (2025),
https://doi.org/10.5194/gmd-18-4789-2025. It uses our existing 21 predictors,
not the paper's 24-feature configuration. Adam at 1e-3, 512-example batches,
20 epochs, and seed 7 are explicit pipeline-test choices, not a claim to
reproduce the paper's unspecified optimizer settings.

The small dataset selects 12 eligible dates across 2003–2005 for training,
and 12 across 2001–2002 for validation, with 1024 reproducibly sampled wet
cells per date. Normalization is fitted on **this training subset only**.
The years 2019–2020 are never read for this test. Sampling is uniform over
wet cells, without area weighting. Shared `dataset.read_example` guarantees
identical predictors and label alignment between indexing and extraction.

Extraction must occur while the teacher writer is inactive, with normal HDF5
locking enabled. Do not read the growing NetCDF concurrently: a reader lock
can make the teacher's next write fail. The extracted small NPZ is independent
of subsequent writes, so training proceeds alongside the teacher without any
year-end dependency. CPU launch scripts are in `experiments/storto_step4/`.

```sh
python veros_control/offline/subset.py /path/to/closed/daily.nc /path/to/subset.npz
python veros_control/offline/fit.py /path/to/subset.npz /path/to/new/output --epochs 20
```

Outputs: `history.csv`, `loss.png`, `report.json`, `best.npz`, and `last.npz`.
Best selection uses validation MSE; epoch zero is included. Reports compare
validation RMSE/bias/MAE in W m-2 against zero correction and a constant
training-mean correction. NPZ checkpoints contain weights, input/output
normalization and model metadata; exact prediction parity is checked after
reloading the best model. These are inference checkpoints, not resumable
optimizer checkpoints. All artifacts are marked `pipeline_preflight_not_production`.

`offline/test_fit.py` checks feature/label alignment, subset date splits,
training improvement, train-only statistics, checkpoint reload and overwrite
protection. Full-dataset fitting and coupling NN fluxes into Veros are not part
of this small preflight; offline validation does not establish online stability.

### Storto full offline heat-flux training

`veros_control/offline/full_fit.py` consumes the **finalized** `dataset/`
from step 3. It refuses to open the teacher NetCDF until `normalization.json`
exists, and checks the complete example index, missing-target exclusions,
normalization schema, wet-cell counts and source-file identity. Never point it
at a manually finalized copy of a still-active teacher file.

The network remains the heat-only 21-input, three-hidden-layer 256-unit ReLU
MLP. Defaults are Adam 1e-4, minibatches of 1024, 400 epochs, seed 7. These are
explicit full-run defaults; the small preflight used different optimizer settings.
The saved training-year normalization is used unchanged, and 2019–2020 test
examples are not read during fitting or best-model selection.

Training shuffles sampled dates and then wet cells within each date. Only one
date's fields and a minibatch reside in memory, rather than the whole dataset.
This is date-local minibatch shuffling, not a global shuffle across all years.
The final short minibatch is padded and masked, so padding contributes no loss
or gradient. Validation streams all validation examples and reports flux RMSE,
bias and MAE, plus zero-flux and training-mean-flux baselines. Training MSE is
the example-weighted average of minibatch losses **during updates**; validation
MSE evaluates the fixed end-of-epoch model. No rollout takes place in fitting.

`resume.pkl` atomically saves weights, Adam moments/count, NumPy shuffle RNG,
completed epoch, best weights/epoch, full history and matching run settings.
`--resume --epochs N` means reach total epoch N. Interrupted partial epochs
are replayed from the last completed epoch. Changing batch size, learning rate,
seed, width or finalized dataset on resume is rejected. Load only trusted
trainer-generated pickle checkpoints. Inference exports (`best.npz`, `last.npz`)
include normalization; `history.csv` and `report.json` are regenerated from the
checkpoint, including on resume.

```sh
python veros_control/offline/full_fit.py /path/to/dataset /path/to/new/fit --epochs 400
python veros_control/offline/full_fit.py /path/to/dataset /path/to/fit --epochs 500 --resume
# Optional one-GPU Slurm launcher; snapshots offline source in a NEW run directory:
sbatch experiments/storto_full/train.slurm /path/to/dataset /path/to/new/run 400
sbatch experiments/storto_full/train.slurm /path/to/dataset /path/to/run 500 resume
```

The launcher is prepared, not submitted. Full-dataset I/O throughput and GPU
training remain to be measured after finalization. `offline/test_full_fit.py`
checks streamed label alignment and split isolation, masked padding, invalid
inputs, physical-unit validation metrics and exact interrupted/uninterrupted
parity of weights, Adam state, shuffle state and history on CPU. Existing small
preflight tests remain separate; neither establishes coupled online stability.

### Storto online heat-flux inference

The isolated `offline/teacher.py` runner now accepts `--heat-mode nudging`
(default, previous teacher behavior), `baseline` (no SST restoring), or `nn`
(requires `--nn-checkpoint best.npz`). SSS restoring and corrected evaporation
remain identical in all three modes. No main research-checkout code is changed.

In NN mode, `offline/online.py` keeps the preceding 24 hourly left-endpoint
samples of the original predictors, computes their means and SST/MLD ranges,
and applies the existing training normalization. Longitude and seasonal encoding
match training; seasonal phase uses the end of the rolling window. Every three
hours, starting at hour 24, the saved pointwise MLP predicts heat corrections in
W/m². The flux is held between inference calls. The first 24 hours use zero NN
correction and no SST restoring, identical to the heat-unrestored baseline.
No future predictor samples or GLORYS targets enter the network.

The predicted correction replaces SST nudging in the non-solar heat flux. The
ice gate is recalculated from this total flux before applying temperature,
salinity and penetrating shortwave forcing. Conversion to Veros's kinematic
heat flux divides by rho0*cp0, without division by surface-layer thickness.
Daily diagnostics retain raw NN flux, actually applied NN flux, total heat flux,
SSS restoring, ocean predictors and GLORYS targets. Per-step heat budgets are
checked. There is no additional NN clipping or spatial correction mask.

Atomic checkpoints additionally include the entire rolling predictor buffer,
the currently held flux, inference clock and neural-checkpoint hash. Resume
rejects a changed model or heat mode. A partial first day and a restart between
inference times are covered by tests. Units/signs, the temperature-dependent
ice gate, and exact synthetic predictor/held-flux restart parity are checked in
`offline/test_online.py`.

`experiments/storto_online/preflight.slurm` runs 72-hour NN, baseline and nudged
trajectories, plus NN restarts at hours 17 and 29. `verify.py` checks finite
outputs, unchanged baseline behavior before NN activation, zero SST restoring,
nonzero learned flux thereafter, and restarted/uninterrupted agreement.
`rollout.slurm` runs matched 2019–2020 trajectories from January 2019 GLORYS
initialization with chronological ERA5 forcing; these are new initialized runs,
not continuations of the 2000–2020 teacher. Run outputs remain outside Git.

`experiments/storto_online/parallel.slurm RUN MODE` runs one of `baseline`,
`nudging`, or `nn` independently, resuming an existing atomic checkpoint.
Submit it once per mode to run the comparison concurrently.

### Storto evaluation and figures

Run these scripts with the experiment's Python environment:

```sh
python veros_control/offline/evaluate.py DATASET BEST_NPZ OUTPUT
python veros_control/offline/evaluate_online.py ONLINE_RUN
python veros_control/offline/plot_storto_figures.py ONLINE_RUN
```

The first evaluates held-out offline heat-flux predictions against nudging
labels, with equal weighting of eligible wet-cell/date examples. The second
compares the three completed January-2019-initialized, 720-day trajectories:
area-weighted SST/SSS RMSE, bias and MAE; daily curves; error maps; applied heat
correction maps. It verifies matching grids, dates and reference fields. The
July–August 2020 reference-interpolation gap is excluded from summary scores.
These scores use saved GLORYS targets, not HadISST observations.

The third reuses the online evaluation maps and daily outputs to reproduce the
layouts of Storto Figures 5–7 for our two-year runs. Seasonal corrections use
JFM/JJA, and MLD differences use March/September 2020. Original palettes and
limits are used except for the requested doubled SST range (−3 to +3 °C).
Seasonal flux means retain the interpolated-reference interval and label it.
The saved MLD uses a 0.01 kg/m³ density threshold relative to the nearest 10-m
level, with a layer-center approximation. These scripts do not rerun Veros.

Validation completed: 72-hour A100 preflight, exact daily-output restart parity,
and all three full 2019–2020 online integrations. This does not establish
multi-decadal stability. Generated datasets, checkpoints, logs and figures
remain excluded from version control.

Run the isolated tests from this worktree root (so an installed research checkout
cannot shadow the package):

```sh
PYTHONPATH="$PWD:$PWD/veros_control/offline" JAX_PLATFORMS=cpu \
  python -m unittest discover -s veros_control/offline -p 'test_*.py'
```
