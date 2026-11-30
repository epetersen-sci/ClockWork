"""One Excel workbook per analysis, built from the dataset: the export every
surface uses.

The Export Data tab, the per-page "save" shortcuts and ``clockwork run`` all call
:func:`build_workbook`, so a number cannot come out of one of them differently
from another. Every table here is built by the same core function the page that
draws it uses; this module only chooses the sheets and their shape.

Shape, everywhere
-----------------
- **Per fly** sheets have one row per fly, ``ID`` and ``Group`` first. A time
  course is one column per bin (``ZT0``, ``ZT0.5`` ...), or for per-minute data one
  row per minute and one column per fly.
- **Group** sheets are GraphPad grouped tables: one row per bin or measure, and a
  ``Mean | SD | N`` block of columns per group, groups alphabetical. ``N`` counts the
  flies with a value — a fly with nothing measured is not a zero.
- **Missing is blank.** The sleep and HMM masks' ``-1`` (not measured) and every NaN
  become empty cells; the workbook is for reading and checking, not for rebuilding
  the raw data.
- **Lighting epochs are separate sheets** (``Per fly - LD``, ``Per fly - DD``). Time-of-
  day tables default to LD for activity and sleep; the period estimates carry the
  epoch they were computed on.
- **Mean period is over rhythmic flies only**, each method by its own call.
- Every workbook ends with a **Parameters** sheet: what was run, with every
  setting, and the export's own choices, so the analysis can be repeated from the
  workbook alone.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr

from clockwork.core import dam_utilities
from clockwork.pipeline import tables as _tables
from clockwork.pipeline.tables import ZT_STAT_ORDER, per_fly_wide, zt_group_summary_table

#: The ``level`` choices: per-fly sheets, group sheets, or both.
LEVELS = ("per_fly", "group", "both")
PARAMETERS_SHEET = "Parameters"
_MAX_SHEET = 31


@dataclass(frozen=True)
class ExportOptions:
    """The export's own choices (recorded on every Parameters sheet)."""

    level: str = "both"
    #: Also write the epoch an analysis does not default to (DD for sleep, ...).
    other_epoch: bool = False
    #: ZT bin width of every time-of-day table.
    bin_minutes: int = 30
    #: Also write per-minute sheets where the analysis has them.
    per_minute: bool = False

    def __post_init__(self):
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")
        if int(self.bin_minutes) <= 0 or 1440 % int(self.bin_minutes):
            raise ValueError("bin_minutes must divide a day (1440 minutes)")

    @property
    def per_fly(self):
        return self.level in ("per_fly", "both")

    @property
    def group(self):
        return self.level in ("group", "both")


@dataclass
class Sheets:
    """The sheets of one workbook as they are built, in order."""

    items: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    #: (section, setting, value) rows for the Parameters sheet.
    notes: list[tuple[str, str, object]] = field(default_factory=list)

    def add(self, name, df):
        if df is not None and not (isinstance(df, pd.DataFrame) and df.empty):
            self.items.append((name, df))

    def note(self, setting, value, section="Units and conventions"):
        self.notes.append((section, setting, value))


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------


def grouped(df, values, *, by=(), group_col="Group", measure_names=None):
    """A group sheet from a per-fly table: one row per ``by`` value (and per
    measure, when there is more than one), a ``Mean | SD | N`` block per group.

    ``N`` is the number of flies with a value.
    """
    values = [v for v in values if v in df.columns]
    if df is None or df.empty or not values or group_col not in df.columns:
        return None
    by = [b for b in by if b in df.columns]
    long = df.melt(id_vars=[group_col, *by], value_vars=values, var_name="Measure", value_name="_v")
    long["_v"] = pd.to_numeric(long["_v"], errors="coerce")
    names = dict(measure_names or {})
    long["Measure"] = pd.Categorical(
        long["Measure"].map(lambda m: names.get(m, m)),
        categories=[names.get(v, v) for v in values],
        ordered=True,
    )
    rows = [*by, "Measure"] if (len(values) > 1 or not by) else list(by)
    agg = (
        long.groupby([*rows, group_col], observed=True, sort=True)["_v"]
        .agg(Mean="mean", SD=lambda x: x.std(ddof=1), N="count")
        .reset_index()
    )
    wide = agg.pivot_table(index=rows, columns=group_col, values=list(ZT_STAT_ORDER), observed=True)
    wide.columns = pd.MultiIndex.from_tuples([(g, s) for s, g in wide.columns], names=["Group", ""])
    groups = sorted({str(g) for g in df[group_col].dropna()})
    wide = wide.reindex(
        columns=pd.MultiIndex.from_tuples([(g, s) for g in groups for s in ZT_STAT_ORDER])
    )
    for g in groups:
        wide[(g, "N")] = wide[(g, "N")].fillna(0).astype(int)
    return wide


def _with_ids(df, *, id_col="id", group_col="group"):
    """``ID`` and ``Group`` first, whatever a core table called them."""
    if df is None or df.empty:
        return df
    out = df.rename(columns={id_col: "ID", group_col: "Group", "fly_id": "ID"})
    if "ID" in out.columns:
        out["ID"] = out["ID"].astype(str)
    lead = [c for c in ("ID", "Group") if c in out.columns]
    out = out[lead + [c for c in out.columns if c not in lead]]
    keys = [c for c in ("Group", "ID") if c in out.columns]
    return out.sort_values(keys, kind="stable").reset_index(drop=True) if keys else out


def epoch_views(ds, default, options):
    """``[(label, view)]`` for the epochs to write: ``default`` first, the other
    one too with ``options.other_epoch``. A recording with no LD/DD boundary has
    one epoch, labelled "" (no suffix on its sheets)."""
    views = _tables.epochs(ds)
    if len(views) == 1:
        label, view = views[0]
        return [("" if label == "full" else label, view)]
    ordered = sorted(views, key=lambda lv: lv[0] != default)
    return ordered if options.other_epoch else ordered[:1]


def _sheet(base, epoch):
    return f"{base} - {epoch}" if epoch else base


def _zt_long(view, var, bin_minutes):
    """The per-fly ZT-binned frame (``ID``, ``Group``, ``zt_bin_minute``,
    ``zt_hours``, ``var``) the pages bin with. Missing minutes are left out of a
    bin's mean; a bin with none measured is NaN."""
    binned = dam_utilities.get_zt_binned_dataframe(view, var, bin_minutes, "mean")
    if binned.empty:
        return binned
    group_of = dam_utilities.fly_group_map(view, default="All flies")
    long = binned.rename(columns={"id": "ID"})
    long["Group"] = long["ID"].map(lambda f: group_of.get(f, "All flies"))
    long["ID"] = long["ID"].astype(str)
    long["zt_hours"] = dam_utilities.zt_bin_to_hours(long["zt_bin_minute"], bin_minutes)
    return long


def _zt_sheets(sheets, view, var, options, epoch, title):
    _note_zt_labels(sheets, options)
    long = _zt_long(view, var, options.bin_minutes)
    if long is None or long.empty:
        return
    if options.per_fly:
        sheets.add(_sheet(f"{title} per fly", epoch), per_fly_wide(long, value_col=var, group_means=False))
    if options.group:
        sheets.add(
            _sheet(f"{title} group", epoch),
            zt_group_summary_table(long.rename(columns={"Group": "group"}), var, options.bin_minutes),
        )


def _note_zt_labels(sheets, options):
    if not any(s == "ZT columns" for _, s, _ in sheets.notes):
        b = options.bin_minutes / 60
        sheets.note(
            "ZT columns",
            f"each bin is labelled by its closing edge: ZT{b:g} holds ZT0-{b:g}, as on the plots",
        )


def per_minute(view, var):
    """One row per minute (``Minute``, ``Day``, ``ZT (h)``), one column per fly,
    cut to the minutes the view covers. ``-1`` (not measured) and NaN are blank."""
    da = view[var].transpose("time", "id")
    if var in dam_utilities.MASK_VARS_WITH_MISSING_SENTINEL or var == "hmm_state":
        da = da.where(da >= 0)
    frame = da.to_pandas()
    frame.columns = [str(c) for c in frame.columns]
    covered = np.flatnonzero(frame.notna().any(axis=1).to_numpy())
    if covered.size == 0:
        return None
    frame = frame.iloc[covered[0] : covered[-1] + 1]
    minutes = np.asarray(frame.index, dtype=float)
    frame.insert(0, "ZT (h)", (minutes % 1440) / 60.0)
    frame.insert(0, "Day", (minutes // 1440).astype(int) + 1)
    frame.index.name = "Minute"
    return frame.reset_index()


def _curve_sheets(sheets, ds, var, axis, label, axis_label, options):
    """Per fly: one row per fly, one column per axis value. Group: one row per
    axis value, Mean/SD/N per group."""
    if var not in ds.data_vars or axis not in ds.coords:
        return
    da = ds[var].transpose("id", axis)
    group_of = dam_utilities.fly_group_map(ds, default="All flies")
    ids = [str(i) for i in ds["id"].values]
    x = np.asarray(ds[axis].values, dtype=float)
    frame = pd.DataFrame(np.asarray(da.values, dtype=float), columns=[f"{v:g}" for v in x])
    frame.insert(0, "Group", [group_of.get(i, "All flies") for i in ds["id"].values])
    frame.insert(0, "ID", ids)
    frame = frame.sort_values(["Group", "ID"], kind="stable").reset_index(drop=True)
    if options.per_fly:
        sheets.add(f"{label} per fly", frame)
    if options.group:
        long = frame.melt(id_vars=["ID", "Group"], var_name=axis_label, value_name="value")
        long[axis_label] = long[axis_label].astype(float)
        sheets.add(f"{label} group", grouped(long, ["value"], by=[axis_label]))
    sheets.note(f"{label} axis", axis_label)


# ---------------------------------------------------------------------------
# Activity, sleep, bouts, sleep states
# ---------------------------------------------------------------------------

_TOTAL_COLS = ["All Day", "Day Only", "Night Only"]


def _totals(sheets, view, var, options, epoch, title):
    from clockwork.core import plotting

    per_fly = plotting.per_fly_summary_table(view, var, bin_size_minutes=options.bin_minutes)
    per_fly = _with_ids(per_fly, id_col="ID", group_col="Group")
    if options.per_fly:
        sheets.add(_sheet(f"{title} totals per fly", epoch), per_fly)
    if options.group:
        sheets.add(_sheet(f"{title} totals group", epoch), grouped(per_fly, _TOTAL_COLS))


def build_activity(ds, options):
    sheets = Sheets()
    for epoch, view in epoch_views(ds, "LD", options):
        _totals(sheets, view, "activity", options, epoch, "Activity")
        _zt_sheets(sheets, view, "activity", options, epoch, "Activity ZT")
        if options.per_minute and options.per_fly:
            sheets.add(_sheet("Activity per minute", epoch), per_minute(view, "activity"))
    sheets.note("Activity totals", "beam crossings in an average day (All Day), ZT0-12 and ZT12-24")
    sheets.note("Activity ZT sheets", "mean beam crossings per minute in each bin")
    return sheets


def build_sleep(ds, options):
    sheets = Sheets()
    for epoch, view in epoch_views(ds, "LD", options):
        _totals(sheets, view, "sleep", options, epoch, "Sleep")
        _zt_sheets(sheets, view, "sleep", options, epoch, "Sleep ZT")
        if options.per_minute and options.per_fly:
            sheets.add(_sheet("Sleep per minute", epoch), per_minute(view, "sleep"))
    sheets.note("Sleep totals", "minutes asleep in an average day (All Day), ZT0-12 and ZT12-24")
    sheets.note("Sleep ZT sheets", "fraction of each bin asleep (0-1)")
    sheets.note("Sleep per minute", "1 asleep, 0 awake, blank not measured")
    return sheets


def build_sleep_bouts(ds, options):
    from clockwork.core import sleep_analysis

    sheets = Sheets()
    measures = ["n_bouts", "median_duration_min", "log_mean_duration_min"]
    for epoch, view in epoch_views(ds, "LD", options):
        summary = _with_ids(sleep_analysis.bout_duration_summary(view))
        if options.per_fly:
            sheets.add(_sheet("Bouts per fly", epoch), summary)
            sheets.add(_sheet("Every bout", epoch), _with_ids(sleep_analysis.raw_bout_dataframe(view)))
        if options.group:
            sheets.add(_sheet("Bouts group", epoch), grouped(summary, measures))
    sheets.note("Bout durations", "minutes; log_mean is the geometric mean of a fly's bouts")
    sheets.note("Bout times", "start_time/end_time in minutes from ZT0 of day 1")
    return sheets


def build_sleep_states(ds, options):
    from clockwork.core import plotting
    from clockwork.core import sleep_state_metrics as ssm

    sheets = Sheets()
    for epoch, view in epoch_views(ds, "LD", options):
        totals = _with_ids(plotting.per_fly_sleep_state_totals(view), id_col="ID", group_col="Group")
        state_cols = [c for c in totals.columns if c not in ("ID", "Group")] if totals is not None else []
        circular = _with_ids(ssm.circular_state_stats(view, bin_size_min=options.bin_minutes))
        init = ssm.compute_initiation_probability(view)
        if options.per_fly:
            sheets.add(_sheet("State totals per fly", epoch), totals)
            sheets.add(_sheet("Gating per fly", epoch), circular)
            if init is not None and not init.empty:
                wide = init.pivot_table(index=["id", "group", "state"], columns="bin_hour", values="probability")
                wide.columns = [f"ZT{c:g}" for c in wide.columns]
                sheets.add(_sheet("Initiation per fly", epoch), _with_ids(wide.reset_index()))
        if options.group:
            sheets.add(_sheet("State totals group", epoch), grouped(totals, state_cols))
            # The gate's phase is a time of day, so it is averaged on the circle.
            sheets.add(_sheet("Gating group", epoch), ssm.group_gates(circular.rename(
                columns={"ID": "id", "Group": "group"}) if circular is not None else None))
            if init is not None and not init.empty:
                sheets.add(
                    _sheet("Initiation group", epoch),
                    grouped(_with_ids(init), ["probability"], by=["state", "bin_hour"]),
                )
    sheets.note("State totals", "minutes in each state in an average day")
    sheets.note("Gating group", "phases averaged circularly (the mean of ZT23 and ZT1 is ZT0)")
    return sheets


# ---------------------------------------------------------------------------
# Period, rhythmicity, spectra, CWT
# ---------------------------------------------------------------------------

_METHODS = (
    # key, label, period var, strength var, strength label, own rhythmic call
    ("ls", "Lomb-Scargle", "ls_period", "ls_power", "LS power", "ls_rhythmic"),
    ("ac", "Autocorrelation", "ac_period", "ac_power", "Rhythmicity index (RI)", "ac_rhythmic"),
    ("cwt", "CWT", "cwt_period", "cwt_rhythmicity", "CWT rhythmicity", "cwt_rhythmic"),
    # MESA has no rhythmic call of its own; see MESA_CALL.
    ("mesa", "MESA", "mesa_period", "mesa_power", "MESA SNR (peak/median)", None),
)
#: The call MESA's group mean period is taken over, MESA having none of its own.
MESA_CALL = "ac_rhythmic"


def _per_fly_frame(ds, columns):
    group_of = dam_utilities.fly_group_map(ds, default="All flies")
    out = {"ID": [str(i) for i in ds["id"].values], "Group": [group_of.get(i, "All flies") for i in ds["id"].values]}
    out.update(columns)
    return _with_ids(pd.DataFrame(out))


def build_period(ds, options):
    sheets = Sheets()
    cols, blocks = {}, []
    for key, label, period, strength, strength_label, call in _METHODS:
        if period not in ds.data_vars:
            continue
        cols[f"{label} period (h)"] = np.asarray(ds[period].values, dtype=float)
        if strength in ds.data_vars:
            cols[f"{label} {strength_label}"] = np.asarray(ds[strength].values, dtype=float)
        flag = call or MESA_CALL
        if flag in ds.coords:
            cols[f"{label} rhythmic"] = np.asarray(ds[flag].values, dtype=bool)
            blocks.append(label)
        sheets.note(f"{label} epoch", ds.attrs.get(f"{key}_phase", ""), section="Period")
    per_fly = _per_fly_frame(ds, cols)
    if options.per_fly:
        sheets.add("Period per fly", per_fly)
    if options.group and blocks:
        parts = []
        for label in blocks:
            keep = per_fly[f"{label} rhythmic"].astype(bool)
            g = grouped(per_fly[keep], [f"{label} period (h)"])
            if g is not None:
                parts.append(g)
        if parts:
            sheets.add("Period group", pd.concat(parts))
    sheets.note("Mean period", "over each method's rhythmic flies only")
    sheets.note("MESA rhythmic", f"MESA has no call of its own; its column is {MESA_CALL}")
    return sheets


def build_rhythmicity(ds, options):
    from clockwork.core.rhythmicity_classification import summarize_rhythmicity

    sheets = Sheets()
    for key, label, period, strength, strength_label, call in _METHODS:
        if call is None or call not in ds.coords or strength not in ds.data_vars:
            continue
        per_fly = _per_fly_frame(
            ds,
            {
                f"{strength_label}": np.asarray(ds[strength].values, dtype=float),
                "Period (h)": np.asarray(ds[period].values, dtype=float) if period in ds else np.nan,
                "Rhythmic": np.asarray(ds[call].values, dtype=bool),
            },
        )
        threshold = ds.attrs.get(
            {"ls": "ls_power_threshold", "ac": "ac_ri_threshold", "cwt": "cwt_rhythmicity_threshold"}[key]
        )
        if options.per_fly:
            sheets.add(f"{label} per fly", per_fly)
        if options.group:
            sheets.add(f"{label} strength group", grouped(per_fly, [strength_label]))
        sheets.note(f"{label} cutoff", threshold, section="Rhythmicity")
    if options.group:
        summary = summarize_rhythmicity(ds)
        if not summary.empty:
            sheets.add("Percent rhythmic", summary.rename(columns={"group": "Group", "algorithm": "Method"}))
    return sheets


def build_spectra(ds, options):
    sheets = Sheets()
    mesa = "mesa_display_periodogram" if "mesa_display_periodogram" in ds else "mesa_periodogram"
    for var, axis, label, axis_label in (
        ("ls_periodogram", "ls_periodogram_periods", "LS", "Period (h)"),
        ("ac_correlogram", "ac_lag", "AC", "Lag (h)"),
        ("cwt_powerseries", "cwt_periodogram_periods", "CWT", "Period (h)"),
        (mesa, "mesa_periodogram_periods", "MESA", "Period (h)"),
    ):
        _curve_sheets(sheets, ds, var, axis, label, axis_label, options)
    sheets.note("Spectra", "as computed, not normalised to each fly's peak (the Periodograms tab normalises)")
    return sheets


def build_cwt_ridges(ds, options):
    sheets = Sheets()
    group_of = dam_utilities.fly_group_map(ds, default="All flies")
    for var, label in (("cwt_ridge_periods", "Ridge period"), ("cwt_ridge_powers", "Ridge power")):
        if var not in ds.data_vars:
            continue
        frame = ds[var].transpose("cwt_time", "id").to_pandas()
        frame.columns = [str(c) for c in frame.columns]
        frame.index = pd.Index(np.asarray(frame.index, dtype=float), name="Hours")
        if options.per_fly:
            sheets.add(f"{label} per fly", frame.reset_index())
        if options.group:
            long = frame.reset_index().melt(id_vars=["Hours"], var_name="ID", value_name="value")
            long["Group"] = long["ID"].map(lambda f: group_of.get(f, group_of.get(str(f), "All flies")))
            sheets.add(f"{label} group", grouped(long, ["value"], by=["Hours"]))
    sheets.note("Hours", f"from the start of the {ds.attrs.get('cwt_phase', 'analysed')} epoch")
    sheets.note("Ridge period", "hours")
    return sheets


def build_scalograms(ds, options):
    from clockwork.pipeline.scalograms import RHYTHMIC_FLAGS, stored_group_average_scalograms

    sheets = Sheets()
    if not options.group:
        sheets.note("Scalograms", "group averages only; nothing per fly is stored")
        return sheets
    for avg in stored_group_average_scalograms(ds):
        frame = pd.DataFrame(
            avg["mean_power"],
            index=pd.Index(np.asarray(avg["period_axis"], dtype=float), name="Period (h) \\ Time (h)"),
            columns=[f"{t:g}" for t in np.asarray(avg["time_h"], dtype=float)],
        )
        sheets.add(f"Scalogram {avg['group']}", frame)
        who = "all flies" if avg["flag"] is None else RHYTHMIC_FLAGS.get(avg["flag"], avg["flag"])
        sheets.note(f"{avg['group']}", f"{avg['n_flies']} flies averaged ({who})", section="Scalograms")
    return sheets


# ---------------------------------------------------------------------------
# HMM, sleep deprivation, phase shift, ultradian, sleep-state wavelets
# ---------------------------------------------------------------------------


def build_hmm(ds, options):
    from clockwork.core.hmm_models import (
        STATE_NAMES_4,
        get_hmm_zt_fractions,
        load_hmm_config_from_attrs,
        state_occupancy_table,
    )

    sheets = Sheets()
    cfg = load_hmm_config_from_attrs(ds)
    n_states = cfg.n_states if cfg is not None else int(np.nanmax(ds["hmm_state"].values)) + 1
    names = list(STATE_NAMES_4[:n_states]) if n_states <= 4 else [f"S{i}" for i in range(n_states)]
    occ = _with_ids(state_occupancy_table(ds, n_states=n_states))
    # The HMM is fitted on ONE epoch and marks every other minute -1, which the
    # binning leaves out; the master is used, never a NaN-masked epoch view, whose
    # NaN would read as "not in this state".
    zt = get_hmm_zt_fractions(ds, bin_size_minutes=options.bin_minutes, n_states=n_states)
    group_of = dam_utilities.fly_group_map(ds, default="All flies")
    zt = zt.rename(columns={"id": "ID"})
    zt["Group"] = zt["ID"].map(lambda f: group_of.get(f, "All flies"))
    zt["ID"] = zt["ID"].astype(str)
    zt["zt_hours"] = dam_utilities.zt_bin_to_hours(zt["zt_bin_minute"], options.bin_minutes)
    _note_zt_labels(sheets, options)
    if options.per_fly:
        sheets.add("Occupancy per fly", occ)
        for name in names:
            sheets.add(f"{name} ZT per fly", per_fly_wide(zt, value_col=f"{name}_pct", group_means=False))
        if options.per_minute:
            sheets.add("States per minute", per_minute(ds, "hmm_state"))
    if options.group:
        sheets.add("Occupancy group", grouped(occ, names))
        for name in names:
            sheets.add(
                f"{name} ZT group",
                zt_group_summary_table(zt.rename(columns={"Group": "group"}), f"{name}_pct", options.bin_minutes),
            )
    sheets.note("Occupancy", "% of the fitted minutes in each state")
    sheets.note("ZT sheets", "fraction of each bin's fitted minutes in the state (0-1)")
    sheets.note("States per minute", ", ".join(f"{i} = {n}" for i, n in enumerate(names)) + "; blank not fitted")
    sheets.note("Epoch", str(ds.attrs.get("hmm_phase", "")), section="HMM")
    return sheets


def build_sleep_deprivation(ds, options):
    from clockwork.core import sleep_deprivation as sd

    sheets = Sheets()
    res = sd.sd_results(ds)
    zt = np.asarray(ds[sd.SD_ZT_DIM].values)
    bin_minutes = int(ds.attrs["sd_bin_size_minutes"])
    group_of = dam_utilities.fly_group_map(ds, default="All")
    ids = [str(i) for i in ds["id"].values]

    def _profile_long(arr):
        frame = pd.DataFrame(arr, columns=zt)
        frame["ID"], frame["Group"] = ids, [group_of.get(i, "All") for i in ds["id"].values]
        long = frame.melt(id_vars=["ID", "Group"], var_name="zt_bin_minute", value_name="sleep")
        long["zt_hours"] = dam_utilities.zt_bin_to_hours(long["zt_bin_minute"].astype(int), bin_minutes)
        return long

    baseline = ds[sd.SD_BASELINE_VAR].transpose("id", sd.SD_ZT_DIM).values.astype(float)
    recovery = ds[sd.SD_RECOVERY_VAR].transpose("id", sd.SD_RECOVERY_DIM, sd.SD_ZT_DIM).values.astype(float)
    profiles = [("Baseline", baseline)]
    for r in range(recovery.shape[1]):
        profiles.append((f"Recovery day {r + 1}", recovery[:, r]))
        profiles.append((f"Difference day {r + 1}", recovery[:, r] - baseline))
    for label, arr in profiles:
        long = _profile_long(arr)
        if options.per_fly:
            sheets.add(f"{label} per fly", per_fly_wide(long, value_col="sleep", group_means=False))
        if options.group:
            sheets.add(f"{label} group", zt_group_summary_table(long.rename(columns={"Group": "group"}), "sleep", bin_minutes))
    totals = _with_ids(res["phase_totals_per_fly"])
    rebound = _with_ids(res["rebound_per_fly"])
    cumulative = _with_ids(res["cumulative_end_per_fly"])
    if options.per_fly:
        sheets.add("Phase totals per fly", totals)
        sheets.add("Rebound per fly", rebound)
        sheets.add("Cumulative per fly", cumulative)
    if options.group:
        sheets.add("Phase totals group", grouped(totals, ["light_sleep_min", "dark_sleep_min", "total_sleep_min"], by=["day_label"]))
        sheets.add("Rebound group", grouped(rebound, ["rebound_pct"], by=["recovery_day", "phase"]))
        sheets.add("Cumulative group", grouped(cumulative, ["cumulative_diff_min"], by=["recovery_day"]))
    sheets.note("Profiles", "fraction of each bin asleep (0-1); difference = recovery - baseline")
    sheets.note("Rebound", "(recovery - baseline) / baseline x 100, per phase (Shaw et al. 2002)")
    return sheets


def build_phase_shift(ds, options):
    from clockwork.core import phase_shift as ps

    sheets = Sheets()
    gres, pres = ps.group_phase_results(ds)
    if gres is not None:
        if options.group:
            sheets.add("Group vs control by day", gres["per_day"])
        if pres is not None:
            per_fly = _with_ids(pres["per_fly"])
            if options.per_fly:
                sheets.add("Phase response per fly", per_fly)
            if options.group:
                sheets.add("Phase response group", ps.summarize_phase_response(pres["per_fly"]))
                sheets.add("No response", pres["dropped"])
        sheets.note("Phase response", "control minus fly, hours: an advance is positive", section="Phase shift")
    fres = ps.fly_phase_results(ds)
    if fres is not None:
        per_fly = _with_ids(fres["per_fly"])
        if options.per_fly:
            sheets.add("Regression per fly", per_fly)
            markers = pd.DataFrame(
                [
                    {"ID": fly, "day_index": d, "marker_minute": m}
                    for fly, days in fres["day_markers"].items()
                    for d, m in days.items()
                ]
            )
            sheets.add("Daily markers", markers)
        if options.group:
            ok = per_fly[per_fly["status"] == "ok"] if "status" in per_fly else per_fly
            sheets.add(
                "Regression group",
                grouped(ok, ["phase_shift_hours", "pre_period_hours", "post_period_hours"]),
            )
        sheets.note("Regression group", "flies whose fit succeeded (status ok)", section="Phase shift")
    return sheets


def build_ultradian(ds, options):
    from clockwork.core import sleep_state_metrics as ssm

    sheets = Sheets()
    per_fly, runs = ssm.ultradian_results(ds)
    per_fly = _with_ids(per_fly)
    if options.per_fly:
        sheets.add("Ultradian per fly", per_fly)
    if options.group:
        sheets.add(
            "Ultradian group",
            grouped(per_fly, ["ls_period_hours", "chisq_peak_period_hours"], by=["phase", "state"]),
        )
        rates = (
            per_fly.assign(
                significant_ls=per_fly["ls_fap"] < 0.05,
                rhythmic_chisq=per_fly["chisq_rhythmic"] == 1,
            )
            .groupby(["phase", "state", "Group"], sort=True)
            .agg(N=("ID", "count"), pct_ls_fap_below_005=("significant_ls", "mean"),
                 pct_chisq_rhythmic=("rhythmic_chisq", "mean"))
            .reset_index()
        )
        rates[["pct_ls_fap_below_005", "pct_chisq_rhythmic"]] *= 100
        sheets.add("Ultradian percent", rates)
    sheets.add("Wavelet runs", runs)
    return sheets


def build_sleep_wavelets(ds, options):
    from clockwork.core import sleep_state_metrics as ssm

    sheets = Sheets()
    runs = ssm.wavelet_runs(ds)
    for row in runs.to_dict("records"):
        cwt = ssm.stored_wavelet_run(ds, group=row["group"], phase=row["phase"])
        if cwt is None:
            continue
        tag = f"{row['group']} {row['phase']}"
        for var in cwt.data_vars:
            m = re.match(r"sleep_cwt_(\w+?)_full_(avg_surface|fly_power)$", str(var))
            if not m:
                continue
            state, kind = m.groups()
            periods = np.asarray(cwt[f"sleep_cwt_{state}_full_period_axis"].values, dtype=float)
            if kind == "avg_surface" and options.group:
                frame = pd.DataFrame(np.asarray(cwt[var].values, dtype=float),
                                     index=pd.Index(periods, name="Period (h) \\ 5-min bin"))
                sheets.add(f"{tag} {state} surface", frame)
            elif kind == "fly_power" and options.per_fly:
                frame = pd.DataFrame(np.asarray(cwt[var].values, dtype=float),
                                     columns=[f"{p:g}" for p in periods])
                frame.insert(0, "ID", [str(i) for i in cwt["id"].values])
                sheets.add(f"{tag} {state} spectra", frame)
    sheets.note("Surfaces", "each fly's surface normalised to its mean, then averaged (Abhilash et al.)")
    return sheets


# ---------------------------------------------------------------------------
# The catalogue
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Analysis:
    key: str
    label: str
    #: None when the dataset holds this analysis; else why the box is greyed out.
    missing: Callable[[xr.Dataset], str | None]
    build: Callable[[xr.Dataset, ExportOptions], Sheets]
    #: Sections of the resolved config that produced it (for Parameters).
    config_sections: tuple[str, ...] = ()
    #: Attr prefixes holding a GUI-only analysis's settings (for Parameters).
    attr_prefixes: tuple[str, ...] = ()
    #: The epoch time-of-day sheets default to, or None.
    default_epoch: str | None = None


def _need(check, message):
    return lambda ds: None if check(ds) else message


def _omitted_or(key, message):
    from clockwork.core import large_components

    def _missing(ds):
        if large_components.was_omitted(ds, key):
            return "Left out when this dataset was saved (Save large components was off)."
        return message

    return _missing


def _spectra_missing(ds):
    if any(v in ds.data_vars for v in ("ls_periodogram", "ac_correlogram", "cwt_powerseries", "mesa_periodogram")):
        return None
    return _omitted_or("spectra", "No period analysis has been run.")(ds)


def _ridges_missing(ds):
    if "cwt_ridge_periods" in ds.data_vars:
        return None
    return _omitted_or("cwt_ridges", "The CWT has not been run.")(ds)


def _scalograms_missing(ds):
    from clockwork.pipeline.scalograms import stored_group_average_scalograms

    if stored_group_average_scalograms(ds):
        return None
    return _omitted_or("cwt_group_scalograms", "No group scalograms computed (Period → Scalograms).")(ds)


def _wavelets_missing(ds):
    from clockwork.core import sleep_state_metrics as ssm

    if ssm.wavelet_runs(ds) is not None:
        return None
    return _omitted_or("sleep_wavelets", "No sleep-state wavelet run (Sleep states → Scalograms).")(ds)


def _has_phase_shift(ds):
    from clockwork.core.result_tables import table_names

    return bool(table_names(ds, "phase_shift_"))


def _has_ultradian(ds):
    from clockwork.core.result_tables import table_names

    return bool(table_names(ds, "sleep_ultradian_per_fly"))


_COMMON = ("inputs", "groups", "curation", "split")
ANALYSES = (
    Analysis("activity", "Activity", _need(lambda d: "activity" in d, "No activity data."),
             build_activity, _COMMON, default_epoch="LD"),
    Analysis("sleep", "Sleep", _need(lambda d: "sleep" in d, "Sleep has not been detected."),
             build_sleep, (*_COMMON, "analyses.sleep"), default_epoch="LD"),
    Analysis("sleep_bouts", "Sleep bouts", _need(lambda d: "duration" in d, "Sleep has not been detected."),
             build_sleep_bouts, (*_COMMON, "analyses.sleep"), default_epoch="LD"),
    Analysis("sleep_states", "Sleep states",
             _need(lambda d: "sleep_long" in d, "Sleep states have not been classified."),
             build_sleep_states, (*_COMMON, "analyses.sleep"), default_epoch="LD"),
    Analysis("period", "Period",
             _need(lambda d: any(f"{m}_period" in d for m in ("ls", "ac", "cwt", "mesa")),
                   "No period analysis has been run."),
             build_period, (*_COMMON, "analyses.period")),
    Analysis("rhythmicity", "Rhythmicity",
             _need(lambda d: any(f"{m}_rhythmic" in d.coords for m in ("ls", "ac", "cwt")),
                   "No rhythmic calls yet (Period → Rhythmicity cutoff)."),
             build_rhythmicity, (*_COMMON, "analyses.period")),
    Analysis("spectra", "Periodograms", _spectra_missing, build_spectra, (*_COMMON, "analyses.period")),
    Analysis("cwt_ridges", "CWT over time", _ridges_missing, build_cwt_ridges, (*_COMMON, "analyses.period")),
    Analysis("scalograms", "CWT group scalograms", _scalograms_missing, build_scalograms,
             (*_COMMON, "analyses.period")),
    Analysis("hmm", "HMM", _need(lambda d: "hmm_state" in d, "The HMM has not been run."),
             build_hmm, (*_COMMON, "analyses.sleep", "analyses.hmm")),
    Analysis("sleep_deprivation", "Sleep deprivation",
             _need(lambda d: "sd_baseline_sleep" in d, "Sleep deprivation has not been run."),
             build_sleep_deprivation, (*_COMMON, "analyses.sleep"), attr_prefixes=("sd_",)),
    Analysis("phase_shift", "Phase shift", _need(_has_phase_shift, "Phase shift has not been run."),
             build_phase_shift, ("inputs", "groups", "curation", "split"), attr_prefixes=("phase_shift_",)),
    Analysis("ultradian", "Ultradian rhythms",
             _need(_has_ultradian, "No sleep-state wavelet run (Sleep states → Scalograms)."),
             build_ultradian, (*_COMMON, "analyses.sleep"), attr_prefixes=("sleep_ultradian_",)),
    Analysis("sleep_wavelets", "Sleep-state scalograms", _wavelets_missing, build_sleep_wavelets,
             (*_COMMON, "analyses.sleep"), attr_prefixes=("sleep_ultradian_params",)),
)
BY_KEY = {a.key: a for a in ANALYSES}


def availability(ds) -> dict[str, str | None]:
    """``{analysis key: None if it can be exported, else why not}``."""
    return {a.key: a.missing(ds) for a in ANALYSES}


# ---------------------------------------------------------------------------
# Parameters sheet
# ---------------------------------------------------------------------------


def _flatten(prefix, value, rows, section):
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, rows, section)
    else:
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(v) for v in value)
        rows.append((section, prefix, value))


def _resolved(ds):
    from clockwork.pipeline.experiment import resolved_config
    from clockwork.pipeline.export import config_from_dataset

    config, notes = config_from_dataset(ds)
    return resolved_config(config, group_columns=dam_utilities.get_group_columns(ds) or None), notes


def _decode_attr(value):
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def parameters_sheet(ds, analysis, options, notes=()):
    """Section | Setting | Value: what ran, with every setting, and this export's
    choices. Ends with the config file that repeats the run."""
    import clockwork
    from clockwork.pipeline.export import settings_yaml

    rows = [
        ("Export", "Analysis", analysis.label),
        ("Export", "Sheets", {"per_fly": "per fly", "group": "group averages", "both": "per fly and group averages"}[options.level]),
        ("Export", "ZT bin (minutes)", int(options.bin_minutes)),
        ("Export", "Non-default epoch included", bool(options.other_epoch)),
        ("Export", "Per-minute sheets", bool(options.per_minute)),
        ("Export", "Exported", _dt.datetime.now().isoformat(timespec="seconds")),
        ("Export", "ClockWork version", clockwork.__version__),
        ("Dataset", "Experiment", ds.attrs.get("experiment_name", "")),
        ("Dataset", "Flies", int(ds.sizes.get("id", 0))),
        ("Dataset", "Groups", ", ".join(sorted({str(g) for g in ds["group"].values})) if "group" in ds.coords else ""),
    ]
    rows += [(sec, name, value) for sec, name, value in notes]
    try:
        resolved, config_notes = _resolved(ds)
    except Exception as exc:  # an unreadable config must not cost the workbook
        resolved, config_notes = {}, [f"The settings could not be read off the dataset: {exc}"]
    for section in analysis.config_sections:
        node = resolved
        for part in section.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node is not None:
            _flatten("", node, rows, f"Settings: {section}")
    for prefix in analysis.attr_prefixes:
        for key in sorted(k for k in ds.attrs if str(k).startswith(prefix) and not str(k).endswith(("__table", "__dataset"))):
            _flatten(str(key), _decode_attr(ds.attrs[key]), rows, "Settings (recorded by the page)")
    for note in config_notes:
        rows.append(("Note", "", note))
    try:
        yaml_text = settings_yaml(ds)
    except Exception:
        yaml_text = ""
    for line in yaml_text.splitlines():
        rows.append(("Config file (clockwork run)", "", line))
    frame = pd.DataFrame(rows, columns=["Section", "Setting", "Value"])
    frame["Value"] = frame["Value"].map(lambda v: "" if v is None else v)
    return frame


# ---------------------------------------------------------------------------
# Building and writing
# ---------------------------------------------------------------------------

_BAD = re.compile(r"[\[\]:*?/\\]")


def _sheet_names(names):
    """Excel-legal, unique sheet names (31 characters, no []:*?/\\)."""
    out, seen = [], set()
    for name in names:
        base = _BAD.sub("-", str(name)).strip("'") or "Sheet"
        cand = base[:_MAX_SHEET]
        k = 2
        while cand.lower() in seen:
            tail = f" ({k})"
            cand = base[: _MAX_SHEET - len(tail)] + tail
            k += 1
        seen.add(cand.lower())
        out.append(cand)
    return out


def build_workbook(ds, key, options=None):
    """``[(sheet name, DataFrame)]`` for one analysis, ending with Parameters.

    Raises ``ValueError`` when ``ds`` holds nothing to export for ``key``.
    """
    options = options or ExportOptions()
    analysis = BY_KEY[key]
    reason = analysis.missing(ds)
    if reason:
        raise ValueError(f"{analysis.label}: {reason}")
    sheets = analysis.build(ds, options)
    names = _sheet_names([n for n, _ in sheets.items] + [PARAMETERS_SHEET])
    out = list(zip(names[:-1], [df for _, df in sheets.items]))
    out.append((names[-1], parameters_sheet(ds, analysis, options, sheets.notes)))
    return out


def write_workbook(target, sheets):
    """Write ``(sheet name, DataFrame)`` pairs to ``target``, a path or a binary
    buffer. An index is written only when it carries something (a ZT bin, a
    period axis, a MultiIndex); a plain row number is noise in a spreadsheet."""
    with pd.ExcelWriter(target, engine="openpyxl") as xl:
        for name, df in sheets:
            keep_index = (
                isinstance(df.columns, pd.MultiIndex)
                or isinstance(df.index, pd.MultiIndex)
                or df.index.name is not None
            )
            df.to_excel(xl, sheet_name=str(name)[:_MAX_SHEET], index=keep_index)


def workbook_filename(ds, key):
    """``<Analysis>_<experiment>.xlsx`` (no experiment part when it has none)."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", BY_KEY[key].label).strip("_")
    return f"{stem}{dam_utilities.experiment_suffix(ds)}.xlsx"
