"""Surface tracer flux conventions shared by forcing and regression tests."""
def surface_tracer_fluxes(qnet, temperature, temperature_target, salinity,
                          salinity_target, precipitation, evaporation,
                          heat_restoring, salt_restoring, rho0, cp0, *,
                          disable_restoring=False, correct_evaporation_sign=False):
    heat_coefficient = 0.0 if disable_restoring else heat_restoring
    salt_coefficient = 0.0 if disable_restoring else salt_restoring
    freshwater = precipitation + evaporation if correct_evaporation_sign else precipitation - evaporation
    return ((qnet + heat_coefficient * (temperature-temperature_target)) / (rho0*cp0),
            salt_coefficient * (salinity-salinity_target) - freshwater * salinity)


# Pre-mask values retain the wet mask but not the temperature-dependent ice gate.
SURFACE_FLUX_DIAGNOSTICS = {
    "qns_era5": ("W m-2", "ERA5 non-solar heat flux before ice gating; positive warms"),
    "qns_restoring": ("W m-2", "Requested restoring heat flux before ice gating; positive warms"),
    "qns_restoring_applied": ("W m-2", "Restoring heat flux after ice gating; positive warms"),
    "qns_applied": ("W m-2", "Total applied non-solar heat flux; positive warms"),
    "salt_flux_era5": ("g kg-1 m s-1", "ERA5 virtual salt flux before ice gating; positive salinifies"),
    "salt_flux_restoring": ("g kg-1 m s-1", "Requested restoring salt flux before ice gating"),
    "salt_flux_restoring_applied": ("g kg-1 m s-1", "Restoring salt flux after ice gating"),
    "salt_flux_applied": ("g kg-1 m s-1", "Total applied virtual salt flux; positive salinifies"),
    "freshwater_era5": ("m s-1", "ERA5 net freshwater input before ice gating; positive freshens"),
    "qsw_era5": ("W m-2", "ERA5 shortwave flux before ice gating; positive warms"),
    "qsw_applied": ("W m-2", "Shortwave boundary flux passed to penetration scheme"),
    "surface_flux_mask": ("1", "Wet mask times ice gate; averages are admitted time fraction"),
}


def surface_flux_diagnostics(qnet, qsol, temperature, temperature_target, salinity,
                             salinity_target, precipitation, evaporation,
                             heat_restoring, salt_restoring, rho0, cp0,
                             wet_mask, ice_gate, heat_applied, salt_applied, *,
                             disable_restoring=False, correct_evaporation_sign=False,
                             enable_shortwave=True):
    """Record forcing components without modifying the solver's arithmetic.

    heat_applied is Veros's kinematic temperature flux (K m/s); salt_applied
    is its virtual salt flux. No NN or penetrating shortwave is part of qns.
    """
    heat_coefficient = 0.0 if disable_restoring else heat_restoring
    salt_coefficient = 0.0 if disable_restoring else salt_restoring
    freshwater = precipitation + evaporation if correct_evaporation_sign else precipitation - evaporation
    qrest = heat_coefficient * (temperature - temperature_target) * wet_mask
    srest = salt_coefficient * (salinity - salinity_target) * wet_mask
    return {
        "qns_era5": qnet * wet_mask,
        "qns_restoring": qrest,
        "qns_restoring_applied": qrest * ice_gate,
        "qns_applied": heat_applied * (rho0 * cp0),
        "salt_flux_era5": -freshwater * salinity * wet_mask,
        "salt_flux_restoring": srest,
        "salt_flux_restoring_applied": srest * ice_gate,
        "salt_flux_applied": salt_applied,
        "freshwater_era5": freshwater * wet_mask,
        "qsw_era5": qsol * wet_mask,
        "qsw_applied": qsol * wet_mask * ice_gate * enable_shortwave,
        "surface_flux_mask": wet_mask * ice_gate,
    }
