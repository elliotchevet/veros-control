# Temporal loss and truncated backpropagation

Defaults remain uniform sample weights and full backpropagation. Training supports:

- `--temporal-loss-weighting uniform|linear`: linear weights increase with sampled
  lead time and have mean one, preserving the existing loss reduction scale.
- `--truncate-bptt-steps N`: detach the ocean-state carry after every N steps,
  after computing that step's loss. Zero disables truncation. Forward states are
  unchanged; all sampled losses still contribute unless endpoint sampling is used.
- The curriculum runner's `--endpoint-loss` requires `--sample-steps` equal to
  `--train-n-steps`. Combined with truncation, only the final segment contributes
  gradients, although the entire forward trajectory is recomputed each update.

For a one-hour tracer step, the endpoint experiment uses horizons 27, 81, 243,
729, 200 updates per stage, `--truncate-bptt-steps 27` and uniform weights. Set
`--sample-steps` to the current horizon. Use the existing curriculum source and
`--reuse-source-normalization` options to retain the original 27h denominators;
pass each stage's best checkpoint to its successor. Weights and Adam are carried
by the existing stage initialization. Truncation settings must match the source;
a legacy full-gradient checkpoint needs an explicit, audited migration before
starting a different objective. Detaching at the end of a single 27h segment
leaves its parameter gradient unchanged.

Candidate scoring and checkpoint selection use the same temporal loss as the
training objective. Checkpoints record temporal weighting, truncation and endpoint
mode. Within-stage resumes preserve sampling and objective settings.

The cached dated path (`MONTHLY_COMPILE_CACHE=1`, dated monthly workers) supports
endpoint targets beyond the next monthly snapshot, up to the following snapshot.
For 729h from a month boundary, it interpolates at 9h into the next model month;
December therefore requires the following January and February GLORYS files.
Missing references raise an error. This extension does not enable multi-month
sampled losses or change the dated ERA5 forcing-buffer implementation.

Truncated gradients omit the dependence of detached states on shared NN weights.
A lower endpoint training loss therefore does not establish improved long-term
rollout accuracy. Evaluate longer trajectories separately.

CPU checks (from the repository root, with the package installed):

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m unittest \
  veros_control.training.test_loss_balancing \
  veros_control.training.test_stability \
  veros_control.training.test_monthly_batches
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python veros_control/training/test_cached_endpoint.py
```

These are analytic gradient, checkpoint, scoring and target-bracketing tests;
they do not claim bitwise parity of full GPU ocean training. Historical 66659
replay implementations and reproduction tests are not included.
