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
