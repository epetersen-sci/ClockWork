"""
sleep_deprivation.py
====================
Core analysis functions for sleep deprivation (SD) experiments.

Supports experiments with baseline LD days, a single SD bout, and recovery
LD days.  Compares baseline-averaged sleep to each post-SD recovery day,
split by light/dark phase, across genotypes.

Scope of the "rebound" metric here (read before interpreting the numbers):
    ``rebound_pct`` is the descriptive Shaw et al. 2002 % — (recovery − baseline) /
    baseline × 100 on STANDARD (5-min-rule) sleep, per phase per recovery day. It is a
    within-cohort readout: there is NO undisturbed-control arm and NO significance test,
    so it describes the observed change, it does not test a hypothesis. Per Abhilash 2026
    Fig 4, a small standard-sleep rebound is the EXPECTED result, not a defect. If a
    control-cohort subtraction / hypothesis test is wanted, that is an additive feature
    (a shared undisturbed-cohort designation) — a user/data-model decision, not built here.
    NOTE: this is distinct from the per-sleep-STATE "rebound" in sleep_state_metrics.py
    (page 9), which is a different quantity (Abhilash "Metric 1", per state) — do not
    conflate the two.

Main entry point:
    compute_sd_analysis()  — runs the full SD comparison pipeline

Helper functions:
    get_experiment_days()          — enumerate LD days in the dataset
    get_day_sleep_traces()         — per-day ZT-binned sleep for the selector plot
    _get_fly_group()               — resolve fly → group label
    _zt_bin_sleep_for_day()        — bin one day of sleep data into ZT bins
"""

import warnings

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


#: The baseline row of the phase-totals tables.
BASELINE_LABEL = "Baseline (avg)"
#: The rebound tables' phase names, in order.
PHASES = ("Light (ZT0-12)", "Dark (ZT12-24)")


def _get_fly_group(ds, fly_id):
    """Return the group label for a fly (genotype-temperature or 'All')."""
    fly_ds = ds.sel(id=fly_id)
    if "group" in ds.coords:
        return str(fly_ds["group"].item())
    elif "genotype" in ds.coords and "temperature" in ds.coords:
        return f"{fly_ds['genotype'].item()}-{fly_ds['temperature'].item()}"
    return "All"


def _fly_groups(ds, fly_ids):
    """Every fly's group label, in ``fly_ids`` order — :func:`_get_fly_group` for
    the whole cohort at once, rather than a ``.sel`` per fly."""
    if "group" in ds.coords:
        return [str(g) for g in ds["group"].values]
    return [_get_fly_group(ds, fid) for fid in fly_ids]


def _fly_id_scalar(fly_id):
    """Normalise a fly ID to a plain Python scalar."""
    if isinstance(fly_id, np.ndarray):
        return fly_id.item() if fly_id.ndim == 0 else fly_id[0]
    if hasattr(fly_id, "item"):
        return fly_id.item()
    return fly_id


def _minutes_from_start(ds, fly_id):
    """
    Return a float array of minutes-from-experiment-start for every timepoint
    of *fly_id*, handling both relative-integer and absolute-datetime time.
    """
    fly_ds = ds.sel(id=fly_id)
    time_vals = fly_ds["time"].values
    if np.issubdtype(time_vals.dtype, np.integer):
        return time_vals.astype(float)
    start_dt = pd.to_datetime(fly_ds["start_datetime"].item())
    return (pd.to_datetime(time_vals) - start_dt).total_seconds() / 60.0


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def get_experiment_days(ds, phase="LD"):
    """
    Return the number of complete days in the requested phase and their boundaries.

    Each day spans 1440 minutes (ZT0 → ZT24).  Only complete days are counted.
    Pass the WHOLE dataset and let ``phase`` bound the count (Stage-2 phase API);
    the default ``"LD"`` counts only the entrained days before the LD→DD boundary.

    Parameters
    ----------
    ds : xr.Dataset
        Whole (or already single-phase) dataset on a relative-minute axis.
    phase : str
        ``"auto"`` (→ LD), ``"LD"``, ``"DD"``, or ``"both"``. Validated via the one
        phase policy. (Feeding an already-LD object with ``"LD"`` is a no-op mask.)

    Returns
    -------
    n_days : int
    day_boundaries : list[tuple[int, int]]
        (start_minute, end_minute) for each day, in the dataset's absolute
        relative-minute units (LD days start at 0; DD days start at the boundary).
    """
    from clockwork.core.dam_utilities import add_phase_metadata, resolve_phase

    # Validate + resolve the phase (we slice by the boundary below, not mask).
    _, phase_used = resolve_phase(
        ds, phase, default="LD", allowed=("LD", "DD", "both"), caller="get_experiment_days"
    )
    fly_id = _fly_id_scalar(ds["id"].values[0])
    mins = _minutes_from_start(ds, fly_id)
    total_minutes = float(mins[-1] - mins[0]) + 1

    if phase_used == "both":
        start_min, end_min = 0.0, total_minutes
    else:
        # phase_used is LD/DD only when a boundary is derivable (else select_phase
        # falls back to "both"), so split_minute is safe here.
        ds2 = ds if "split_minute" in ds.coords else add_phase_metadata(ds)
        sm = float(int(ds2["split_minute"].min().item()))
        if phase_used == "LD":
            start_min, end_min = 0.0, min(sm, total_minutes)
        else:  # DD
            start_min, end_min = sm, total_minutes

    n_days = int((end_min - start_min) // 1440)
    base = int(start_min)
    day_boundaries = [(base + d * 1440, base + (d + 1) * 1440) for d in range(n_days)]
    return n_days, day_boundaries


def _build_minutes_array(ds):
    """
    Return a 1-D float array of minutes-from-experiment-start for the shared
    time axis, handling both relative-integer and absolute-datetime time.
    """
    time_vals = ds["time"].values
    if np.issubdtype(time_vals.dtype, np.integer):
        return time_vals.astype(float)
    # Absolute time: use first fly's start_datetime as reference
    start_dt = pd.to_datetime(ds["start_datetime"].values[0])
    return (pd.to_datetime(time_vals) - start_dt).total_seconds() / 60.0


def _bin_sleep_array(sleep_2d, mins, n_days, zt_bins, bin_size_minutes):
    """
    Bin a (time, n_flies) sleep array into (n_flies, n_days, n_bins).

    Parameters
    ----------
    sleep_2d : np.ndarray, shape (n_time, n_flies)
    mins : np.ndarray, shape (n_time,)
    n_days : int
    zt_bins : np.ndarray
    bin_size_minutes : int

    Returns
    -------
    np.ndarray, shape (n_flies, n_days, n_bins)
    """
    n_flies = sleep_2d.shape[1]
    n_bins = len(zt_bins)

    # Compute day index and ZT minute for every timepoint
    day_idx = (mins // 1440).astype(int)
    zt_minute = mins % 1440
    bin_idx = np.clip(np.digitize(zt_minute, zt_bins) - 1, 0, n_bins - 1)

    result = np.full((n_flies, n_days, n_bins), np.nan)
    for d in range(n_days):
        day_mask = day_idx == d
        if not day_mask.any():
            continue
        for b in range(n_bins):
            cell_mask = day_mask & (bin_idx == b)
            if cell_mask.any():
                result[:, d, b] = np.nanmean(sleep_2d[cell_mask, :], axis=0)

    return result


def get_day_sleep_traces(ds, bin_size_minutes=15):
    """
    Return per-day ZT-binned sleep traces averaged across all flies.

    Used by the Streamlit page to show the interactive SD-window selector.

    Parameters
    ----------
    ds : xr.Dataset
        Must contain 'sleep' variable.
    bin_size_minutes : int

    Returns
    -------
    pd.DataFrame
        Columns: day (int, 0-indexed), zt_bin_minute, sleep_mean, sleep_sem
    """
    if "sleep" not in ds.data_vars:
        raise ValueError("Dataset must contain 'sleep' variable. Run sleep analysis first.")

    n_days, _ = get_experiment_days(ds)
    zt_bins = np.arange(0, 1440, bin_size_minutes)

    # Extract full sleep array as (time, n_flies), replace -1 sentinel with NaN
    mins = _build_minutes_array(ds)
    sleep_da = ds["sleep"].transpose("time", "id")
    sleep_2d = sleep_da.values.astype(float)
    sleep_2d = np.where(sleep_2d < 0, np.nan, sleep_2d)

    # Bin into (n_flies, n_days, n_bins)
    binned = _bin_sleep_array(sleep_2d, mins, n_days, zt_bins, bin_size_minutes)

    # Average across flies → (n_days, n_bins) mean and SEM
    records = []
    for d in range(n_days):
        for b, zt in enumerate(zt_bins):
            vals = binned[:, d, b]
            valid = vals[~np.isnan(vals)]
            if len(valid) == 0:
                continue
            records.append(
                {
                    "day": d,
                    "zt_bin_minute": zt,
                    "sleep_mean": np.mean(valid),
                    "sleep_sem": valid.std(ddof=1) / np.sqrt(len(valid)) if len(valid) > 1 else 0.0,
                }
            )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------


#: What sleep deprivation writes onto the dataset (ARCHITECTURE rule 6: every name
#: under ``sd_``). The two arrays are the per-fly result; every table the page and
#: the exports show is a function of them, rebuilt by :func:`sd_results`.
SD_ZT_DIM = "sd_zt_bin"
SD_RECOVERY_DIM = "sd_recovery_day"
SD_BASELINE_VAR = "sd_baseline_sleep"
SD_RECOVERY_VAR = "sd_recovery_sleep"


def _sd_per_fly(ds, sd_start_zt_minutes, sd_duration_minutes, sd_day_index, bin_size_minutes, phase):
    """The per-fly result: each fly's baseline ZT profile and its recovery-day ones.

    Returns ``(fly_ids, baseline, recovery, zt_bins, n_baseline_days)``, where
    ``baseline`` is ``(fly, bin)`` — the fly's mean over the baseline days — and
    ``recovery`` is ``(fly, recovery day, bin)``. Both hold the FRACTION of each bin
    spent asleep. A fly with no measured minute in a day (or in every baseline day)
    has an all-NaN row there, which every summary reads as "absent".
    """
    if "sleep" not in ds.data_vars:
        raise ValueError("Dataset must contain 'sleep' variable.")

    # Phase API (Stage-2): SD is an LD-structured protocol. Validate the requested
    # phase (LD only) and restrict to the LD calendar days so day indexing and ZT
    # binning cover only the SD epoch. We slice by the boundary rather than mask,
    # so the int8 'sleep' dtype is preserved and out-of-phase -1 minutes are simply
    # outside the analysed range. Feeding an already-LD object is a no-op slice.
    from clockwork.core.dam_utilities import resolve_phase

    _, phase_used = resolve_phase(
        ds, phase, default="LD", allowed=("LD",), caller="compute_sd_analysis"
    )
    n_days, _ = get_experiment_days(ds, phase=phase_used)
    ds = ds.sel(time=(ds["time"] >= 0) & (ds["time"] < n_days * 1440))
    if sd_day_index < 0 or sd_day_index >= n_days:
        raise ValueError(f"sd_day_index={sd_day_index} is out of range (0–{n_days - 1}).")

    baseline_day_indices = list(range(0, sd_day_index))
    recovery_day_indices = list(range(sd_day_index + 1, n_days))

    if len(baseline_day_indices) == 0:
        raise ValueError("No baseline days before the SD day. SD must not be on the first day.")
    if len(recovery_day_indices) == 0:
        raise ValueError("No recovery days after the SD day. SD must not be on the last day.")

    zt_bins = np.arange(0, 1440, bin_size_minutes)

    fly_ids = [_fly_id_scalar(fid) for fid in ds["id"].values]
    mins = _build_minutes_array(ds)
    sleep_2d = ds["sleep"].transpose("time", "id").values.astype(float)
    sleep_2d = np.where(sleep_2d < 0, np.nan, sleep_2d)

    # (fly, day, bin). A day with nothing measured is all-NaN, so it adds nothing
    # to the baseline mean below — the same as leaving it out.
    binned_3d = _bin_sleep_array(sleep_2d, mins, n_days, zt_bins, bin_size_minutes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN bins
        baseline = np.nanmean(binned_3d[:, baseline_day_indices, :], axis=1)
    recovery = binned_3d[:, recovery_day_indices, :]
    return fly_ids, baseline, recovery, zt_bins, len(baseline_day_indices)


def _present(row):
    return not np.all(np.isnan(row))


def summarise_sd(fly_ids, fly_groups, baseline, recovery, zt_bins, bin_size_minutes, sd_params,
                 n_baseline_days):
    """Every SD table, from the per-fly arrays :func:`_sd_per_fly` returns.

    ``fly_groups`` is each fly's group label, in ``fly_ids`` order. See
    :func:`compute_sd_analysis` for the dict this returns.
    """
    n_bins = len(zt_bins)
    n_recovery_days = recovery.shape[1]
    fly_groups = dict(zip(fly_ids, fly_groups))
    fly_baseline = {
        fid: baseline[i] for i, fid in enumerate(fly_ids) if _present(baseline[i])
    }
    # {recovery day number: {fly: bins}}
    fly_recovery = {
        rec_num: {
            fid: recovery[i, rec_num - 1]
            for i, fid in enumerate(fly_ids)
            if _present(recovery[i, rec_num - 1])
        }
        for rec_num in range(1, n_recovery_days + 1)
    }

    groups = sorted(set(fly_groups.values()))

    def _group_profile(fly_bin_dict):
        """Aggregate per-fly bin arrays into a group-level DataFrame."""
        records = []
        for grp in groups:
            grp_flies = [fid for fid in fly_ids if fly_groups[fid] == grp and fid in fly_bin_dict]
            if not grp_flies:
                continue
            stacked = np.stack([fly_bin_dict[fid] for fid in grp_flies])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean_vals = np.nanmean(stacked, axis=0)
            n_vals = np.sum(~np.isnan(stacked), axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                sem_vals = np.where(
                    n_vals > 1,
                    np.nanstd(stacked, axis=0, ddof=1) / np.sqrt(n_vals),
                    0.0,
                )
            for b in range(n_bins):
                records.append(
                    {
                        "zt_bin_minute": zt_bins[b],
                        "group": grp,
                        "mean": mean_vals[b],
                        "sem": sem_vals[b],
                        "n": int(n_vals[b]),
                    }
                )
        return pd.DataFrame(records)

    baseline_profile = _group_profile(fly_baseline)

    recovery_profiles = {}
    difference_profiles = {}
    cumulative_diffs = {}

    for rec_num, fly_rec in fly_recovery.items():
        recovery_profiles[rec_num] = _group_profile(fly_rec)

        # Per-fly difference (recovery − baseline)
        fly_diff = {
            fid: fly_rec[fid] - fly_baseline[fid]
            for fid in fly_ids
            if fid in fly_rec and fid in fly_baseline
        }
        difference_profiles[rec_num] = _group_profile(fly_diff)

        # Cumulative difference (running sum across ZT bins), fraction-per-bin to minutes
        fly_cum = {fid: np.nancumsum(diff * bin_size_minutes) for fid, diff in fly_diff.items()}
        cumulative_diffs[rec_num] = _group_profile(fly_cum)

    # ------------------------------------------------------------------
    # Phase totals (light ZT0-12, dark ZT12-24) in minutes of sleep, per fly;
    # the group table is their mean.
    # ------------------------------------------------------------------
    light_mask = zt_bins < 720
    dark_mask = zt_bins >= 720

    def _phase_minutes(arr):
        return (
            np.nansum(arr[light_mask]) * bin_size_minutes,
            np.nansum(arr[dark_mask]) * bin_size_minutes,
        )

    fly_records = []
    for fid in fly_ids:
        if fid in fly_baseline:
            light, dark = _phase_minutes(fly_baseline[fid])
            fly_records.append(
                {"id": fid, "group": fly_groups[fid], "day_label": BASELINE_LABEL,
                 "light_sleep_min": light, "dark_sleep_min": dark,
                 "total_sleep_min": light + dark}
            )
        for rec_num, fly_rec in fly_recovery.items():
            if fid not in fly_rec:
                continue
            light, dark = _phase_minutes(fly_rec[fid])
            fly_records.append(
                {"id": fid, "group": fly_groups[fid], "day_label": f"Recovery Day {rec_num}",
                 "light_sleep_min": light, "dark_sleep_min": dark,
                 "total_sleep_min": light + dark}
            )
    phase_totals_per_fly = pd.DataFrame(
        fly_records,
        columns=["id", "group", "day_label", "light_sleep_min", "dark_sleep_min", "total_sleep_min"],
    )

    day_order = [BASELINE_LABEL] + [f"Recovery Day {n}" for n in fly_recovery]
    phase_records = []
    for grp in groups:
        for day in day_order:
            rows = phase_totals_per_fly[
                (phase_totals_per_fly["group"] == grp) & (phase_totals_per_fly["day_label"] == day)
            ]
            if rows.empty:
                continue
            light, dark = rows["light_sleep_min"].mean(), rows["dark_sleep_min"].mean()
            phase_records.append(
                {"group": grp, "day_label": day, "light_sleep_min": light,
                 "dark_sleep_min": dark, "total_sleep_min": light + dark}
            )
    phase_totals = pd.DataFrame(phase_records)

    # ------------------------------------------------------------------
    # Sleep rebound % = (recovery − baseline) / baseline × 100
    # (Shaw et al. 2002 metric, computed per phase per recovery day), per fly;
    # the group table is their mean. A fly with no baseline sleep in a phase
    # has no rebound for it.
    # ------------------------------------------------------------------
    rebound_fly_records = []
    for fid in fly_ids:
        if fid not in fly_baseline:
            continue
        bl = dict(zip(PHASES, _phase_minutes(fly_baseline[fid])))
        for rec_num, fly_rec in fly_recovery.items():
            if fid not in fly_rec:
                continue
            rec = dict(zip(PHASES, _phase_minutes(fly_rec[fid])))
            for phase_name in PHASES:
                if bl[phase_name] > 0:
                    rebound_fly_records.append(
                        {"id": fid, "group": fly_groups[fid], "recovery_day": rec_num,
                         "phase": phase_name,
                         "rebound_pct": (rec[phase_name] - bl[phase_name]) / bl[phase_name] * 100}
                    )
    rebound_per_fly = pd.DataFrame(
        rebound_fly_records, columns=["id", "group", "recovery_day", "phase", "rebound_pct"]
    )
    rebound_pct = (
        rebound_per_fly.groupby(["group", "recovery_day", "phase"], sort=False)["rebound_pct"]
        .mean()
        .reset_index()
        if not rebound_per_fly.empty
        else pd.DataFrame(columns=["group", "recovery_day", "phase", "rebound_pct"])
    )
    if not rebound_pct.empty:
        rebound_pct["_g"] = rebound_pct["group"].map({g: i for i, g in enumerate(groups)})
        rebound_pct["_p"] = rebound_pct["phase"].map({p: i for i, p in enumerate(PHASES)})
        rebound_pct = (
            rebound_pct.sort_values(["_g", "recovery_day", "_p"])
            .drop(columns=["_g", "_p"])
            .reset_index(drop=True)
        )

    # Each fly's cumulative difference at the end of each recovery day (ZT24).
    cumulative_end_per_fly = pd.DataFrame(
        [
            {"id": fid, "group": fly_groups[fid], "recovery_day": rec_num,
             "cumulative_diff_min": float(
                 np.nancumsum((fly_rec[fid] - fly_baseline[fid]) * bin_size_minutes)[-1]
             )}
            for rec_num, fly_rec in fly_recovery.items()
            for fid in fly_ids
            if fid in fly_baseline and fid in fly_rec
        ],
        columns=["id", "group", "recovery_day", "cumulative_diff_min"],
    )

    return {
        "baseline_profile": baseline_profile,
        "recovery_profiles": recovery_profiles,
        "difference_profiles": difference_profiles,
        "cumulative_diff": cumulative_diffs,
        "phase_totals": phase_totals,
        "rebound_pct": rebound_pct,
        "phase_totals_per_fly": phase_totals_per_fly,
        "rebound_per_fly": rebound_per_fly,
        "cumulative_end_per_fly": cumulative_end_per_fly,
        "sd_params": dict(sd_params),
        "n_baseline_days": int(n_baseline_days),
        "n_recovery_days": int(n_recovery_days),
    }


def _sd_params(sd_start_zt_minutes, sd_duration_minutes, sd_day_index, bin_size_minutes):
    return {
        "sd_start_zt_minutes": int(sd_start_zt_minutes),
        "sd_duration_minutes": int(sd_duration_minutes),
        "sd_day_index": int(sd_day_index),
        "bin_size_minutes": int(bin_size_minutes),
    }


def compute_sd_analysis(
    ds, sd_start_zt_minutes, sd_duration_minutes, sd_day_index, bin_size_minutes=15, phase="auto"
):
    """
    Run the full sleep-deprivation comparison pipeline.

    Parameters
    ----------
    ds : xr.Dataset
        Must have 'sleep' variable (from sleep_analysis).
    sd_start_zt_minutes : int
        ZT time in minutes when SD begins (e.g. 720 for ZT12).
    sd_duration_minutes : int
        Duration of SD in minutes (e.g. 360 for 6 h).
    sd_day_index : int
        0-indexed day on which SD occurs.
    bin_size_minutes : int
        Bin size for ZT profiles (default 15).

    Returns
    -------
    dict with keys:
        baseline_profile    — DataFrame (zt_bin_minute, group, mean, sem, n)
        recovery_profiles   — dict[int, DataFrame] keyed by recovery day number (1, 2, …)
        difference_profiles — dict[int, DataFrame] (recovery − baseline per bin)
        cumulative_diff     — dict[int, DataFrame] (running sum of difference)
        phase_totals        — DataFrame (group, day_label, light_sleep_min, dark_sleep_min, total_sleep_min)
        rebound_pct         — DataFrame (group, recovery_day, phase, rebound_pct)
        phase_totals_per_fly — DataFrame (id, group, day_label, light/dark/total_sleep_min):
                              the per-fly rows phase_totals is the group mean of
        rebound_per_fly     — DataFrame (id, group, recovery_day, phase, rebound_pct)
        cumulative_end_per_fly — DataFrame (id, group, recovery_day, cumulative_diff_min):
                              each fly's cumulative difference at ZT24
        sd_params           — dict of the SD parameters used
        n_baseline_days     — int
        n_recovery_days     — int

    To keep the result, use :func:`add_sd_results`, which stores it on the dataset;
    :func:`sd_results` rebuilds this same dict from what it stored.
    """
    fly_ids, baseline, recovery, zt_bins, n_baseline = _sd_per_fly(
        ds, sd_start_zt_minutes, sd_duration_minutes, sd_day_index, bin_size_minutes, phase
    )
    return summarise_sd(
        fly_ids,
        _fly_groups(ds, fly_ids),
        baseline,
        recovery,
        zt_bins,
        bin_size_minutes,
        _sd_params(sd_start_zt_minutes, sd_duration_minutes, sd_day_index, bin_size_minutes),
        n_baseline,
    )


def drop_sd_results(ds):
    """``ds`` without any sleep-deprivation result (ARCHITECTURE rule 7)."""
    from clockwork.core.dam_utilities import drop_outputs_with_prefix

    return drop_outputs_with_prefix(ds, ("sd_",))


def add_sd_results(
    ds, sd_start_zt_minutes, sd_duration_minutes, sd_day_index, bin_size_minutes=15, phase="LD"
):
    """Run sleep deprivation and store its result on ``ds`` (a new dataset).

    Writes ``sd_baseline_sleep`` (id × ``sd_zt_bin``) and ``sd_recovery_sleep``
    (id × ``sd_recovery_day`` × ``sd_zt_bin``) — the fraction of each ZT bin each
    fly slept, NaN where nothing was measured — and the parameters as ``sd_*``
    attrs. Any earlier SD result is dropped first, so the dataset only ever holds
    the latest run. :func:`sd_results` turns them back into every table.
    """
    fly_ids, baseline, recovery, zt_bins, n_baseline = _sd_per_fly(
        ds, sd_start_zt_minutes, sd_duration_minutes, sd_day_index, bin_size_minutes, phase
    )
    out = drop_sd_results(ds)
    # The arrays are in ds['id'] order (_sd_per_fly reads ds['id']), so they take
    # the dataset's own id coordinate rather than a rebuilt one.
    rec_days = np.arange(1, recovery.shape[1] + 1)
    out = out.assign_coords({SD_ZT_DIM: zt_bins, SD_RECOVERY_DIM: rec_days})
    out[SD_BASELINE_VAR] = (("id", SD_ZT_DIM), baseline)
    out[SD_RECOVERY_VAR] = (("id", SD_RECOVERY_DIM, SD_ZT_DIM), recovery)
    for name in (SD_BASELINE_VAR, SD_RECOVERY_VAR):
        out[name].attrs.update(units="fraction of bin asleep", missing="NaN = no measured minute")
    out[SD_ZT_DIM].attrs.update(units="minutes after ZT0 (bin start)")
    out.attrs.update(
        sd_day_number=int(sd_day_index) + 1,
        sd_day_index=int(sd_day_index),
        sd_start_zt_minutes=int(sd_start_zt_minutes),
        sd_duration_minutes=int(sd_duration_minutes),
        sd_bin_size_minutes=int(bin_size_minutes),
        sd_phase="LD",
        sd_n_baseline_days=int(n_baseline),
        sd_n_recovery_days=int(recovery.shape[1]),
    )
    return out


def sd_results(ds):
    """The tables of the SD result stored on ``ds``, or None when there is none —
    the same dict :func:`compute_sd_analysis` returns for the run that stored it."""
    if SD_BASELINE_VAR not in ds.data_vars or SD_RECOVERY_VAR not in ds.data_vars:
        return None
    attrs = ds.attrs
    fly_ids = [_fly_id_scalar(fid) for fid in ds["id"].values]
    baseline = ds[SD_BASELINE_VAR].transpose("id", SD_ZT_DIM).values.astype(float)
    recovery = ds[SD_RECOVERY_VAR].transpose("id", SD_RECOVERY_DIM, SD_ZT_DIM).values.astype(float)
    zt_bins = ds[SD_ZT_DIM].values
    bin_size = int(attrs["sd_bin_size_minutes"])
    return summarise_sd(
        fly_ids,
        _fly_groups(ds, fly_ids),
        baseline,
        recovery,
        zt_bins,
        bin_size,
        _sd_params(
            attrs["sd_start_zt_minutes"],
            attrs["sd_duration_minutes"],
            attrs.get("sd_day_index", int(attrs.get("sd_day_number", 1)) - 1),
            bin_size,
        ),
        int(attrs.get("sd_n_baseline_days", attrs.get("sd_day_index", 0))),
    )
