"""
Utility module to detect completed analyses from xarray Dataset variable names.
"""

import xarray as xr

from clockwork.core.result_tables import table_names


def detect_analyses(ds: xr.Dataset) -> dict:
    """
    Inspect data_vars in a loaded xarray Dataset to determine which analyses
    have already been completed.

    Parameters
    ----------
    ds : xr.Dataset
        The loaded dataset to inspect.

    Returns
    -------
    dict
        Keys are analysis names, values are booleans indicating completion.
        Example: {'sleep': True, 'cwt': False, 'lomb_scargle': True, ...}
    """
    var_names = set(ds.data_vars)

    return {
        "preprocessing": "is_alive" in var_names,
        "sleep": "sleep" in var_names,
        "cwt": any(v.startswith("cwt_") for v in var_names),
        "lomb_scargle": any(v.startswith("ls_") for v in var_names),
        "autocorrelation": any(v.startswith("ac_") for v in var_names),
        "hmm": any(v.startswith("hmm_") for v in var_names),
        # SD stores its per-fly result (sleep_deprivation.add_sd_results). A dataset
        # saved before that carries only the sd_* parameters, and no result to show.
        "sleep_deprivation": "sd_baseline_sleep" in var_names,
        # Phase shift stores its results as tables (phase_shift.add_group_phase_results
        # / add_fly_phase_results). An older dataset has only the parameters.
        "phase_shift": bool(table_names(ds, "phase_shift_")),
        "sleep_states": "sleep_long" in var_names,
        "sleep_ultradian": bool(table_names(ds, "sleep_ultradian_per_fly")),
    }


def get_status_label(completed: bool) -> str:
    """Return a human-readable status string."""
    return "Completed" if completed else "Not run"


def format_status_summary(analyses: dict) -> str:
    """
    Format analysis detection results into a readable summary string.

    Parameters
    ----------
    analyses : dict
        Output of detect_analyses().

    Returns
    -------
    str
        Multi-line summary of analysis status.
    """
    display_names = {
        "preprocessing": "Preprocessing (curation)",
        "sleep": "Sleep Analysis",
        "cwt": "CWT (Continuous Wavelet Transform)",
        "lomb_scargle": "Lomb-Scargle Periodogram",
        "autocorrelation": "Autocorrelation",
        "hmm": "HMM (Hidden Markov Model)",
        "sleep_deprivation": "Sleep Deprivation",
        "phase_shift": "Phase Shift (light pulse)",
        "sleep_states": "Sleep State Classification",
        "sleep_ultradian": "Ultradian rhythmicity (sleep states)",
    }

    lines = []
    for key, completed in analyses.items():
        name = display_names.get(key, key)
        status = get_status_label(completed)
        lines.append(f"  {name}: {status}")
    return "\n".join(lines)
