"""
dam_utilities.py
================
Core data transformation utilities for the Pythomics pipeline.

Handles the workflow from raw DAM DataFrames through to analysis-ready
xarray Datasets, and provides binning utilities used throughout the app.

Pipeline order:
  1. read_data_and_metadata()       — load raw DAM data via MetadataProcessor
  2. convert_to_relative_time()     — convert DatetimeIndex to integer minutes
  3. create_xarray_dataset()        — build the xarray Dataset with coordinates
  4. curate_dead_animals()          — identify and remove dead flies (computes 'moving' internally)
  5. split_xarray_dataset()         — separate LD / DD phases (after curation)

Legacy helpers (kept for compatibility):
  - split_activity_dataframe()     — separate LD/DD on raw pandas DataFrames
  - trim_first_dd_day()            — discard first DD calendar day (pandas)

Downstream helpers:
  - get_zt_binned_dataframe()       — ZT-bin data per fly for plotting/export

Time representation note:
  The dataset can store time as either absolute datetime64 or relative integer
  minutes (starting from 0).  The attribute 'time_is_relative_minutes' (1/0)
  flags which is active.  All functions here check this attribute and handle
  both cases.
"""

import datetime
from collections import Counter

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from clockwork.core import dam_processor


def _as_numpy_array(values) -> np.ndarray:
    """Materialize values as a plain ``np.ndarray``.

    pandas 2.x with pyarrow can expose string columns as ``ArrowStringArray``
    (via ``.values`` / ExtensionArray). xarray cannot index those backends
    (``TypeError: Invalid array type`` on ``.sel`` / ``.isel``). Always convert
    pandas objects through ``to_numpy()`` so Dataset storage stays numpy-backed.
    """
    if isinstance(values, np.ndarray):
        return values
    if isinstance(values, (pd.Series, pd.Index)):
        return np.asarray(values.to_numpy())
    to_numpy = getattr(values, "to_numpy", None)
    if callable(to_numpy):
        return np.asarray(to_numpy())
    return np.asarray(values)


def _needs_numpy_materialization(data) -> bool:
    """True when xarray's indexer cannot wrap ``data`` (e.g. raw ArrowStringArray)."""
    if isinstance(data, np.ndarray):
        return False
    module = type(data).__module__ or ""
    if module.startswith(("dask.", "sparse", "cupy.", "jax.", "pint.")):
        return False
    try:
        from xarray.core.indexing import as_indexable

        as_indexable(data)
        return False
    except TypeError:
        return True
    except Exception:
        # Unknown backend — leave alone rather than force-convert.
        return False


def ensure_numpy_backed(ds: xr.Dataset) -> xr.Dataset:
    """Replace storage that xarray cannot index with plain numpy arrays.

    Fixes ``TypeError: Invalid array type: ArrowStringArray`` (and similar
    pandas ExtensionArrays) on ``.sel`` / ``.isel``. Idempotent: values that
    xarray can already index are left unchanged.
    """
    coord_updates = {}
    for name, da in ds.coords.items():
        if not _needs_numpy_materialization(da.variable._data):
            continue
        coord_updates[name] = (da.dims, _as_numpy_array(da.values))
    if coord_updates:
        ds = ds.assign_coords(coord_updates)

    var_updates = {}
    for name, da in ds.data_vars.items():
        if not _needs_numpy_materialization(da.variable._data):
            continue
        var_updates[name] = xr.Variable(da.dims, _as_numpy_array(da.values), attrs=da.attrs)
    if var_updates:
        ds = ds.assign(var_updates)
    return ds


def resolve_export_dir(ds=None, working_dir=None):
    """Return the canonical base directory for on-disk exports.

    Every export (NetCDF save, SCAMP export, group-averaged scalograms, …)
    should default to the user's WORKING FOLDER — the directory that holds the
    metadata file / the loaded ``.nc`` — so results land next to their
    experiment files, not in whatever directory Streamlit happened to be
    launched from (the old ``os.getcwd()`` fallback dumped a stray
    ``Averaged Scalograms/`` under ``app/``).

    Precedence (first that names an existing directory wins):
      1. ``ds.attrs['source_data_dir']`` — the working folder stamped at load
         (the metadata file's directory on a raw load). A plain string, so it
         survives the NetCDF round-trip: a reloaded ``.nc`` still exports to
         that folder when it exists.
      2. ``working_dir`` — the current session working directory (the metadata
         directory on a raw load, or the ``.nc``'s directory on a reload).

    The returned path is always ABSOLUTE, so a relative candidate can never be
    silently re-interpreted against the app's launch directory. If neither
    candidate names an existing directory, returns ``working_dir`` (absolute)
    when set, else the current working directory — so an export never silently
    vanishes.
    """
    import os

    _attrs = getattr(ds, "attrs", None) if ds is not None else None
    if _attrs:
        _sd = _attrs.get("source_data_dir")
        if isinstance(_sd, str) and _sd and os.path.isdir(_sd):
            return os.path.abspath(_sd)
    if working_dir and os.path.isdir(working_dir):
        return os.path.abspath(working_dir)
    return os.path.abspath(working_dir) if working_dir else os.getcwd()


def sanitize_experiment_name(name):
    """Filename-safe form of an experiment name, since it becomes a folder name.

    Runs of anything that is not a letter or digit collapse to one underscore, so
    a name typed as ``"exp 8 (repeat)"`` cannot produce a path separator, a drive
    letter or a character Windows refuses. Capped at 60 characters because the
    result is only one component of a path that already includes the user's
    working folder.
    """
    import re

    return "_".join(p for p in re.split(r"[^A-Za-z0-9]+", str(name or "")) if p)[:60]


def experiment_name_from_path(metadata_path):
    """Short experiment name guessed from the metadata file's name.

    Only a STARTING POINT — the import page offers it in an editable field, because
    a filename is a weak source: the convention is not enforced anywhere, and a file
    named plainly ``metadata.xlsx`` carries nothing at all.

    The word ``metadata`` is what every one of these files has in common, so it
    carries no information and is dropped; what is left names the run::

        metadata_exp8_8_18_26.xlsx -> 'exp8_8_18_26'
        exp6_metadata.csv          -> 'exp6'
        metadata.csv               -> ''          (nothing left to name it with)

    Returns ``''`` when the name held nothing but ``metadata``, which callers treat
    as "no experiment name": exports then land in the unsuffixed folder, exactly
    where they went before this existed.
    """
    import os
    import re

    # Both separators, not os.path.basename. basename follows the convention
    # of whatever machine is running, so a Windows path read on Linux has no
    # directory part at all: the whole string becomes the "filename", every
    # directory in it survives the split below, and a run ends up exporting to
    # a folder named after its own drive letter. CI caught exactly that.
    #
    # Which OS reads the string should not change what the file is called. A
    # literal backslash IS legal in a POSIX filename, but this domain does not
    # produce one, and a pasted Windows path is far likelier than a file named
    # with a backslash in it.
    tail = str(metadata_path or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem = os.path.splitext(tail)[0]
    kept = [p for p in re.split(r"[^A-Za-z0-9]+", stem) if p and p.lower() != "metadata"]
    return sanitize_experiment_name("_".join(kept))


def experiment_suffix_for_name(name):
    """The suffix a given name would produce: ``'exp 8'`` -> ``'_exp_8'``, ``''`` -> ``''``.

    Split out so the import page can show the user which folder their typed name
    will create, BEFORE the dataset exists to be asked. Both paths therefore format
    the name the same way, instead of the preview and the real thing agreeing only
    by inspection.
    """
    clean = sanitize_experiment_name(name)
    return f"_{clean}" if clean else ""


def experiment_suffix(ds=None):
    """``'_exp8_8_18_26'`` to append to an export folder name, or ``''``.

    Two experiments routinely share one working folder — the metadata files of a
    paired run sit side by side — so without this their exports land in the same
    ``Graph Exports/`` and the second overwrites the first.

    The DATASET is the only authority. The name is stamped into
    ``attrs['experiment_name']`` at load and rides through the NetCDF round-trip,
    so a reloaded ``.nc`` still exports beside its own experiment. Reading it from
    anywhere else — a session key, the current text input — would let a name left
    over from the previously loaded experiment redirect this one's exports, which
    is a silent wrong answer rather than a visible failure. A dataset saved before
    the name existed simply has none and exports exactly where it always did.
    """
    _attrs = getattr(ds, "attrs", None) if ds is not None else None
    name = _attrs.get("experiment_name") if _attrs else ""
    # Sanitised on the way out as well as in, so a dataset stamped before the rule
    # existed — or edited by hand — still cannot put a separator in a folder name.
    return experiment_suffix_for_name(name)


def read_data_and_metadata(metadata_path, data_folder):
    """
    Convenience wrapper: load raw DAM data and metadata in one call.

    Parameters
    ----------
    metadata_path : str
        Path to CSV or Excel metadata file.
    data_folder : str
        Directory containing MonitorXXX.txt files.

    Returns
    -------
    metadata : pd.DataFrame
    all_data : pd.DataFrame  (DatetimeIndex, columns = fly IDs)
    """
    dp = dam_processor.MetadataProcessor(metadata_path, data_folder)
    metadata, all_data = dp.run()
    return metadata, all_data


def split_activity_dataframe(
    df_activity: pd.DataFrame, df_metadata: pd.DataFrame, progress_callback=None
) -> tuple:
    """
    Split activity data into LD and DD phases using the 'first_DD_day' in metadata.

    For each fly column the data is split at its individual first_DD_day so that
    experiments with different dark-cycle start dates are handled correctly.

    Parameters
    ----------
    df_activity : pd.DataFrame
        Activity data with DatetimeIndex; columns are fly IDs.
    df_metadata : pd.DataFrame
        Metadata containing 'first_DD_day' and 'id' columns.
    progress_callback : callable, optional
        Called as callback(completed, total) for UI progress bars.

    Returns
    -------
    ld_data : pd.DataFrame  — data from start up to (but not including) first_DD_day
    dd_data : pd.DataFrame  — data from first_DD_day to stop
    """
    if not isinstance(df_activity.index, pd.DatetimeIndex):
        try:
            df_activity.index = pd.to_datetime(df_activity.index)
        except Exception as e:
            raise ValueError(
                f"\nWARNING: Activity data must have datetime indices. Error: {e}"
            ) from e
    if "first_DD_day" not in df_metadata.columns or "id" not in df_metadata.columns:
        raise ValueError("df_metadata must contain 'first_DD_day' and 'id' columns.")

    df_metadata["first_DD_day"] = dam_processor.parse_metadata_datetimes(df_metadata["first_DD_day"])
    id_metadata = df_metadata.set_index("id")

    ld_data = pd.DataFrame()
    dd_data = pd.DataFrame()

    _split_total = len(df_activity.columns)
    for _split_idx, fly_id in enumerate(
        tqdm(df_activity.columns, desc="Splitting Activity Data: ")
    ):
        current_column_data = df_activity[fly_id]

        try:
            start_time = id_metadata.loc[fly_id, "start_datetime"]
            stop_time = id_metadata.loc[fly_id, "stop_datetime"]
            DD_day = id_metadata.loc[fly_id, "first_DD_day"]
        except Exception as e:
            raise ValueError(f"\nWARNING: Time value not found for fly {fly_id}. Error: {e}") from e

        # LD phase: start up to (but not including) first dark day
        fly_ld = current_column_data[
            (current_column_data.index >= start_time) & (current_column_data.index < DD_day)
        ]

        # DD phase: first dark day to stop
        fly_dd = current_column_data[
            (current_column_data.index >= DD_day) & (current_column_data.index < stop_time)
        ]

        # Merge — pandas aligns by index and fills missing time points with NaN
        ld_data = ld_data.merge(fly_ld, left_index=True, right_index=True, how="outer")
        dd_data = dd_data.merge(fly_dd, left_index=True, right_index=True, how="outer")

        if progress_callback:
            progress_callback(_split_idx + 1, _split_total)

    # Drop rows where every column is NaN
    ld_data = ld_data.dropna(how="all")
    dd_data = dd_data.dropna(how="all")

    return ld_data, dd_data


def trim_first_dd_day(dd_data: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """
    Remove the first calendar day of DD from each fly's data.

    The first day of constant darkness often carries lingering LD entrainment
    effects and is routinely discarded before circadian analysis.  For each
    fly, all timepoints on the calendar date of its ``first_DD_day`` are
    removed (i.e. up to but not including midnight of the following day).

    Parameters
    ----------
    dd_data : pd.DataFrame
        Activity data with DatetimeIndex; columns are fly IDs.
    metadata : pd.DataFrame
        Must contain 'id' and 'first_DD_day' columns.

    Returns
    -------
    pd.DataFrame
        Same structure with first-DD-day rows set to NaN per fly.
    """
    if not isinstance(dd_data.index, pd.DatetimeIndex):
        raise ValueError("dd_data must have a DatetimeIndex.")

    metadata = metadata.copy()
    metadata["first_DD_day"] = dam_processor.parse_metadata_datetimes(metadata["first_DD_day"])
    id_meta = metadata.set_index("id")

    trimmed = dd_data.copy()
    for fly_id in trimmed.columns:
        if fly_id in id_meta.index:
            dd_start = id_meta.loc[fly_id, "first_DD_day"]
            dd_start = pd.Timestamp(dd_start)
            next_day = dd_start.normalize() + pd.Timedelta(days=1)
            mask = (trimmed.index >= dd_start) & (trimmed.index < next_day)
            trimmed.loc[mask, fly_id] = np.nan

    # Drop rows that are now entirely NaN
    trimmed = trimmed.dropna(how="all")
    return trimmed


def convert_to_relative_time(dam_data: pd.DataFrame, metadata: pd.DataFrame = None) -> pd.DataFrame:
    """
    Convert a DatetimeIndex DataFrame to a relative integer-minute index,
    aligning each fly to ITS OWN start_datetime so that every fly's first
    recorded minute lands at integer index 0.

    This avoids leading-NaN padding for flies whose recording started later
    than the earliest fly, and makes datasets from runs months apart directly
    comparable / combinable on a shared time axis.

    Each fly's column is sliced from its `start_datetime` to `stop_datetime`,
    reindexed to a contiguous 1-minute grid (NaN where samples are missing),
    then stacked into a (max_length, n_flies) matrix.  Shorter recordings are
    padded with NaN at the TAIL only.

    Parameters
    ----------
    dam_data : pd.DataFrame
        Activity data with DatetimeIndex.
    metadata : pd.DataFrame
        Must contain 'id', 'start_datetime', and 'stop_datetime' columns.
        Required — global-min alignment is no longer supported because it
        produces front-padding artifacts for late-starting flies.

    Returns
    -------
    pd.DataFrame
        Integer-indexed DataFrame [0, 1, ..., max_length-1]; columns are
        fly IDs in the same order as in `dam_data`.
    """
    if not isinstance(dam_data.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex to convert to relative time.")
    if metadata is None:
        raise ValueError(
            "convert_to_relative_time now requires a metadata DataFrame "
            "(with 'id', 'start_datetime', 'stop_datetime') to align each fly "
            "to its own start time."
        )

    meta = metadata.copy()
    meta["start_datetime"] = dam_processor.parse_metadata_datetimes(meta["start_datetime"])
    meta["stop_datetime"] = dam_processor.parse_metadata_datetimes(meta["stop_datetime"])
    id_meta = meta.set_index("id")

    per_fly_arrays = {}
    max_len = 0
    for fly_id in dam_data.columns:
        if fly_id not in id_meta.index:
            raise KeyError(f"Fly id {fly_id!r} missing from metadata.")

        # DAM monitor timestamps are minute-aligned (HH:MM:00), while metadata can
        # carry fractional-second values from spreadsheets (e.g. HH:MM:59.995).
        # Reindexing against an unaligned per-fly grid can turn valid series into
        # all-NaN columns. Snap bounds to minute resolution before building the grid.
        start_raw = pd.Timestamp(id_meta.loc[fly_id, "start_datetime"])
        stop_raw = pd.Timestamp(id_meta.loc[fly_id, "stop_datetime"])
        start = start_raw.ceil("min")
        stop = stop_raw.floor("min")
        if stop < start:
            raise ValueError(
                f"Invalid time window for fly {fly_id!r}: "
                f"start={start_raw}, stop={stop_raw} after minute alignment."
            )
        fly_grid = pd.date_range(start=start, end=stop, freq="1min")
        col = dam_data[fly_id].reindex(fly_grid)
        per_fly_arrays[fly_id] = col.values
        if len(col) > max_len:
            max_len = len(col)

    aligned = {}
    for fly_id, vals in per_fly_arrays.items():
        if len(vals) < max_len:
            padded = np.full(max_len, np.nan, dtype=float)
            padded[: len(vals)] = vals
            aligned[fly_id] = padded
        else:
            aligned[fly_id] = vals

    out = pd.DataFrame(
        aligned, index=pd.RangeIndex(max_len, name="time"), columns=list(dam_data.columns)
    )
    return out


# =============================================================================
# Group definition — which metadata columns define the comparison "group".
# Historically the group was hard-wired to genotype[-temperature]. These helpers
# let the group be defined by ANY chosen metadata columns (e.g. add sex, or use
# genotype alone). Every candidate column is also stored as its own per-id coord,
# so the group can be re-derived on an already-built dataset without re-ingesting.
# =============================================================================

# Columns that can NEVER define a group: per-fly ids / filenames / monitor+region
# numbers, and the experiment-timing columns. Datetime-typed columns are excluded
# additionally by dtype in group_defining_columns (robust to future column names).
#: Coord names that datasets saved before 2026-10-08 used for two metadata
#: columns, mapped to the column names every dataset now uses. Those versions
#: parsed ``pulse_time`` ("ZT21") into a float ``pulse_zt_hour`` (21.0) at import,
#: so the same column had two names and two spellings of its values (BACKLOG
#: 21). Now the coord holds the metadata's own text under the column's own name,
#: and the hour is parsed when an analysis needs it (:func:`pulse_zt_hours`).
#: Read-side only: :func:`migrate_legacy_pulse_coords` translates older files.
LEGACY_PULSE_COORDS = {
    "pulse_zt_hour": "pulse_time",
    "pulse_duration_minutes": "pulse_duration_min",
}

#: Columns that are never sensible grouping factors. `region_id` and `id` identify
#: individual flies, so grouping on them gives one fly per group; the datetimes are
#: timing, not treatment. `Monitor` is deliberately NOT here: a monitor is a physical
#: device, and monitor-level effects are a real thing to go looking for.
GROUP_EXCLUDE_COLUMNS = (
    "file",
    "region_id",
    "id",
    "start_datetime",
    "stop_datetime",
    "first_DD_day",
)


def _parse_zt_hour(cell):
    """Parse a metadata ``pulse_time`` cell into a ZT hour, or NaN if blank.

    Accepts the lab's own shorthand and the bare number equally: ``"ZT15"``,
    ``"zt15"``, ``"ZT 15"``, ``"15"``, ``15``, ``"15.5"``. A blank cell means the
    cohort received no pulse and yields NaN — never 0, which is a real ZT.
    """
    if cell is None:
        return float("nan")
    if isinstance(cell, (int, float)) and not isinstance(cell, bool):
        return float("nan") if pd.isna(cell) else float(cell)
    text = str(cell).strip()
    if text == "" or text.lower() in ("nan", "none", "na"):
        return float("nan")
    if text.upper().startswith("ZT"):
        text = text[2:].strip()
    try:
        return float(text)
    except ValueError:
        raise ValueError(
            f"Unparseable pulse_time cell {cell!r}. Write the pulse date and time in the "
            f"same format as start_datetime (e.g. '1/17/2024 0:00'), or a ZT hour like "
            f"'ZT15', or leave it blank for a cohort that received no light pulse."
        ) from None


def _pulse_datetime(cell):
    """A metadata ``pulse_time`` cell written as a date-time, as a Timestamp.

    The pulse is written the same way as ``start_datetime`` (e.g. ``1/17/2024
    0:00``), so its day and its ZT both follow from the fly's own start (ZT0).
    Returns None for a blank cell and for the older ZT-hour shorthand (``ZT15``,
    ``15``), which :func:`_parse_zt_hour` reads instead.
    """
    if cell is None or isinstance(cell, bool):
        return None
    if isinstance(cell, (pd.Timestamp, np.datetime64)) or hasattr(cell, "year"):
        ts = pd.Timestamp(cell)
        return None if pd.isna(ts) else ts
    if isinstance(cell, (int, float)):
        return None
    text = str(cell).strip()
    if text == "" or text.lower() in ("nan", "none", "na", "nat") or text.upper().startswith("ZT"):
        return None
    try:
        float(text)
        return None
    except ValueError:
        pass
    try:
        ts = pd.Timestamp(pd.to_datetime(text))
    except (ValueError, TypeError):
        return None
    return None if pd.isna(ts) else ts


#: The metadata's light-pulse columns: when the pulse began, written in the same
#: format as ``start_datetime`` (blank = no pulse), and how long it lasted in
#: minutes (0 for an unpulsed control). Import maps them onto the ``pulse_time``
#: (the ZT the pulse fell at, plus a ``pulse_datetime`` coord) and
#: ``pulse_duration_min`` coords every analysis reads.
PULSE_DATETIME_COLUMN = "pulse_datetime"
PULSE_DURATION_COLUMN = "pulse_duration"


def normalize_pulse_columns(metadata, *, first_row=2):
    """Map the ``pulse_datetime`` / ``pulse_duration`` metadata columns onto the
    ``pulse_time`` / ``pulse_duration_min`` columns import reads, checking them.

    A blank ``pulse_datetime`` is an unpulsed fly, and its ``pulse_duration`` must
    be 0 or blank (blank is read as 0). A filled one must be a date and time — the
    ZT-hour shorthand belongs to the older ``pulse_time`` column — and needs a
    duration above 0. Files written with ``pulse_time`` / ``pulse_duration_min``
    pass through unchanged, under their own rules.

    ``first_row`` is the spreadsheet row of ``metadata``'s first row, so errors
    name rows the user can find (2: row 1 is the header).

    Raises ``ValueError`` naming the rows when a cell cannot be read, a pulse has
    no duration, or a duration has no pulse.
    """
    has_dt = PULSE_DATETIME_COLUMN in metadata.columns
    has_dur = PULSE_DURATION_COLUMN in metadata.columns
    if not (has_dt or has_dur):
        return metadata
    for new, old in ((PULSE_DATETIME_COLUMN, "pulse_time"), (PULSE_DURATION_COLUMN, "pulse_duration_min")):
        if new in metadata.columns and old in metadata.columns:
            raise ValueError(
                f"The metadata has both '{new}' and '{old}'. They hold the same thing; "
                f"keep '{new}' and delete '{old}'."
            )
    if has_dur and not has_dt:
        raise ValueError(
            f"The metadata has '{PULSE_DURATION_COLUMN}' but no '{PULSE_DATETIME_COLUMN}'. "
            "Add the pulse's date and time (blank for an unpulsed control)."
        )

    out = metadata.copy()
    cells = out[PULSE_DATETIME_COLUMN].to_numpy()
    blank = np.array(
        [c is None or (isinstance(c, float) and np.isnan(c)) or str(c).strip() in ("", "NaT", "nan") for c in cells]
    )
    stamps = [None if b else _pulse_datetime(c) for c, b in zip(cells, blank)]
    unread = [i for i, (s, b) in enumerate(zip(stamps, blank)) if not b and s is None]

    def _rows(idx):
        return ", ".join(str(first_row + i) for i in idx[:10]) + (" ..." if len(idx) > 10 else "")

    if unread:
        raise ValueError(
            f"{len(unread)} '{PULSE_DATETIME_COLUMN}' value(s) could not be read as a date "
            f"and time (spreadsheet row(s) {_rows(unread)}; e.g. {cells[unread[0]]!r}). "
            "Write it in the same format as start_datetime, or leave it blank for a "
            "fly that got no pulse."
        )

    if has_dur:
        raw = out[PULSE_DURATION_COLUMN]
        dur = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
        bad = [i for i, (r, d) in enumerate(zip(raw, dur)) if np.isnan(d) and str(r).strip() not in ("", "nan", "None")]
        if bad:
            raise ValueError(
                f"{len(bad)} '{PULSE_DURATION_COLUMN}' value(s) are not a number of minutes "
                f"(spreadsheet row(s) {_rows(bad)}; e.g. {raw.iloc[bad[0]]!r})."
            )
    else:
        dur = np.full(len(out), np.nan)
    # An unpulsed fly's duration is 0 whether written or left blank.
    dur = np.where(blank & np.isnan(dur), 0.0, dur)
    no_duration = [i for i in range(len(out)) if not blank[i] and not (dur[i] > 0)]
    if no_duration:
        raise ValueError(
            f"{len(no_duration)} row(s) have a '{PULSE_DATETIME_COLUMN}' but no "
            f"'{PULSE_DURATION_COLUMN}' above 0 (spreadsheet row(s) {_rows(no_duration)}). "
            "Write the pulse length in minutes."
        )
    stray = [i for i in range(len(out)) if blank[i] and dur[i] != 0]
    if stray:
        raise ValueError(
            f"{len(stray)} row(s) have a '{PULSE_DURATION_COLUMN}' above 0 but no "
            f"'{PULSE_DATETIME_COLUMN}' (spreadsheet row(s) {_rows(stray)}). Add the "
            "pulse's date and time, or write 0 for an unpulsed control."
        )

    # ISO text, "" where unpulsed: a column of Timestamps and blanks becomes
    # datetime64 with NaT, and import reads the pulse back from text either way.
    out["pulse_time"] = pd.Series(
        ["" if s is None else s.isoformat() for s in stamps], index=out.index, dtype=object
    )
    out["pulse_duration_min"] = dur.astype("float32")
    return out.drop(columns=[c for c in (PULSE_DATETIME_COLUMN, PULSE_DURATION_COLUMN) if c in out.columns])


def pulse_zt_hours(ds):
    """Each fly's light-pulse time as a ZT hour (float64), NaN where unpulsed.

    ``pulse_time`` is stored as the metadata wrote it ("ZT15", "zt15", "15"), so
    every analysis that needs the number parses it here, the same way. Raises
    ``ValueError`` when the dataset has no ``pulse_time``.
    """
    if "pulse_time" not in ds.coords:
        raise ValueError(
            "This dataset has no light-pulse columns. Add 'pulse_datetime' (the pulse's "
            "date and time, in the same format as start_datetime) and 'pulse_duration' "
            "(minutes) to the metadata (see example_data/metadata_light_pulse.xlsx) and reload it."
        )
    return np.array([_parse_zt_hour(v) for v in np.asarray(ds["pulse_time"].values)], dtype="float64")


#: Coord holding each fly's pulse as ZT text ("ZT14"), a grouping factor.
PULSE_ZT_COORD = "pulse_ZT"
#: ``pulse_ZT`` of an unpulsed fly when the coord is worked out here.
NO_PULSE_LABEL = "no pulse"


def add_pulse_zt(ds):
    """``ds`` with a ``pulse_ZT`` grouping coord and a 0 duration for unpulsed flies.

    A ``pulse_ZT`` column from the metadata is kept as written. Otherwise it is
    worked out from ``pulse_time``: ``"ZT14"``, and :data:`NO_PULSE_LABEL` where
    the fly had no pulse. It is added to ``metadata_coords`` so it is offered as
    a grouping factor. ``pulse_duration_min`` is set to 0 where it is blank and
    the fly had no pulse.
    """
    out = ds
    if PULSE_ZT_COORD not in out.coords:
        hours = pulse_zt_hours(out)
        text = np.array(
            [f"ZT{h:g}" if np.isfinite(h) else NO_PULSE_LABEL for h in hours], dtype=object
        )
        out = out.assign_coords({PULSE_ZT_COORD: ("id", _as_numpy_array(text))})
        out.attrs = dict(ds.attrs)
        recorded = [str(v) for v in np.atleast_1d(out.attrs.get("metadata_coords", []))]
        out.attrs["metadata_coords"] = recorded + [PULSE_ZT_COORD]
    if "pulse_duration_min" in out.coords:
        unpulsed = ~np.isfinite(pulse_zt_hours(out))
        dur = np.asarray(out["pulse_duration_min"].values, dtype="float32")
        fill = unpulsed & ~np.isfinite(dur)
        if fill.any():
            attrs = dict(out.attrs)
            out = out.assign_coords(pulse_duration_min=("id", np.where(fill, 0.0, dur).astype("float32")))
            out.attrs = attrs
    return out


def migrate_legacy_pulse_coords(ds):
    """Rename an older dataset's pulse coords to the names datasets now use.

    ``pulse_zt_hour`` (a parsed float) becomes ``pulse_time`` text, written
    "ZT21" for 21.0 and "" where unpulsed: the original spelling was not kept,
    so this is the one place it is chosen. ``pulse_duration_minutes`` becomes
    ``pulse_duration_min`` unchanged. The grouping attrs that name them are
    rewritten to match. A dataset already using the new names is returned as is.
    """
    old = [c for c in LEGACY_PULSE_COORDS if c in ds.coords]
    if not old:
        return ds
    out = ds
    if "pulse_zt_hour" in out.coords and "pulse_time" not in out.coords:
        hours = np.asarray(out["pulse_zt_hour"].values, dtype="float64")
        text = np.array([f"ZT{h:g}" if np.isfinite(h) else "" for h in hours], dtype=object)
        out = out.assign_coords(pulse_time=("id", _as_numpy_array(text)))
    if "pulse_duration_minutes" in out.coords and "pulse_duration_min" not in out.coords:
        out = out.assign_coords(
            pulse_duration_min=("id", np.asarray(out["pulse_duration_minutes"].values, dtype="float32"))
        )
    out = out.drop_vars([c for c in LEGACY_PULSE_COORDS if c in out.coords])
    out.attrs = dict(ds.attrs)
    for key in ("group_columns", "group_coord_names", "metadata_coords"):
        if key in out.attrs:
            out.attrs[key] = [LEGACY_PULSE_COORDS.get(str(c), str(c)) for c in np.atleast_1d(out.attrs[key])]
    return out


def group_defining_columns(metadata: pd.DataFrame):
    """Return the metadata columns eligible to define a comparison group: every
    column except the ids/filenames/monitor numbers/timing columns
    (GROUP_EXCLUDE_COLUMNS) and any datetime-typed column (caught by dtype, so a
    date column is excluded regardless of its name). Order follows the metadata."""
    import pandas.api.types as pdt

    out = []
    for col in metadata.columns:
        if col in GROUP_EXCLUDE_COLUMNS:
            continue
        if pdt.is_datetime64_any_dtype(metadata[col]):
            continue
        out.append(col)
    return out


def derive_group_labels(metadata: pd.DataFrame, group_columns):
    """Per-id group label = the chosen metadata columns joined by '-', as a Series
    indexed by id. With ``group_columns == ['genotype', 'temperature']`` this
    reproduces the historical label EXACTLY (byte-identical). Missing/NaN cells
    become the literal 'nan' in the joined label (kept explicit rather than dropped,
    so a partially-annotated fly stays visibly distinct). Returns None if none of the
    requested columns are present."""
    meta_idx = metadata.set_index("id") if "id" in metadata.columns else metadata
    cols = [c for c in group_columns if c in meta_idx.columns]
    if not cols:
        return None
    # The same builder import and Redefine groups use, so the Import page's
    # preview shows the labels the dataset will actually get.
    label = join_group_labels([meta_idx[c].to_numpy() for c in cols])
    return pd.Series(label, index=meta_idx.index)


def fly_group_map(ds, default="All Flies"):
    """``{fly id: group label}`` for every fly, read off the coords in one pass.

    The label is ``group`` when present, else ``genotype-temperature``, else
    ``default``. Both ids and labels go through ``.item()`` first, so they are the
    same Python values a per-fly ``ds.sel(id=f)[coord].item()`` returned. That is
    what callers used to do, one ``.sel`` per fly, which on thousands of flies
    was most of a page's rerun. (Formatting the numpy scalar instead is NOT the
    same: a float32 coord prints as ``0.1`` rather than ``0.10000000149011612``.)
    """

    def _item(v):
        return v.item() if hasattr(v, "item") else v

    ids = [_item(v) for v in ds["id"].values]
    if "group" in ds.coords:
        labels = [str(_item(g)) for g in ds["group"].values]
    elif "genotype" in ds.coords and "temperature" in ds.coords:
        labels = [
            f"{_item(g)}-{_item(t)}"
            for g, t in zip(ds["genotype"].values, ds["temperature"].values)
        ]
    else:
        labels = [default] * len(ids)
    return dict(zip(ids, labels))


def group_meta(table, columns, group_col="group"):
    """``{group label: {column: value}}`` from a per-fly table (one row per fly,
    e.g. :func:`clockwork.core.facets.fly_factor_table`). Each group's values are
    those of its first fly; values are strings."""
    cols = [c for c in columns if c in table.columns]
    first = table.drop_duplicates(subset=[group_col])
    return {
        str(row[group_col]): {c: str(row[c]) for c in cols} for _, row in first.iterrows()
    }


def matched_controls(meta, column, value, match_on=None):
    """Pair every group with the control group that matches it.

    ``meta`` is ``{group: {column: value}}`` (:func:`group_meta`). A group's
    control is the group whose ``column`` is ``value`` and whose ``match_on``
    columns (default: every other column in ``meta``) equal the group's own — so
    with groups by genotype, sex and temperature and ``genotype = mitoGFP``, each
    group is paired with mitoGFP of the same sex and temperature.

    Returns ``{group: control group or None}``; a control maps to itself, and a
    group with no matching control maps to None. Raises ``ValueError`` when two
    control groups share one ``match_on`` key, since the pairing would be
    ambiguous.
    """
    column, value = str(column), str(value)
    cols = list(dict.fromkeys(c for m in meta.values() for c in m))
    if column not in cols:
        raise ValueError(f"{column!r} is not one of the grouping columns {cols}")
    if match_on is None:
        match_on = [c for c in cols if c != column]
    match_on = [str(c) for c in match_on]
    missing = [c for c in match_on if c not in cols]
    if missing:
        raise ValueError(f"match_on columns {missing} are not among the grouping columns {cols}")
    by_key = {}
    for grp, m in meta.items():
        if m.get(column) == value:
            by_key.setdefault(tuple(m.get(c) for c in match_on), []).append(grp)
    ambiguous = {k: v for k, v in by_key.items() if len(v) > 1}
    if ambiguous:
        raise ValueError(
            f"More than one {value!r} group shares the same {match_on} key: "
            f"{ambiguous}. The control would be ambiguous — add the distinguishing "
            "column to the grouping."
        )
    return {
        grp: by_key.get(tuple(m.get(c) for c in match_on), [None])[0] for grp, m in meta.items()
    }


def get_group_columns(ds):
    """Return the list of metadata columns currently defining ``ds['group']`` (read
    from ``ds.attrs['group_columns']``), robust to netCDF's single-element-list →
    scalar round-trip. Empty list if the dataset predates group-column tracking."""
    val = ds.attrs.get("group_columns")
    if val is None:
        return []
    return [str(v) for v in np.atleast_1d(val)]


def get_group_coord_names(ds):
    """The per-id coord names behind ``ds['group']``.

    Every metadata column is now stored under its own name, so these are the
    same as :func:`get_group_columns`; the attr is still read first, because
    datasets saved before that recorded the two separately (BACKLOG 21).
    """
    recorded = ds.attrs.get("group_coord_names")
    names = np.atleast_1d(recorded) if recorded is not None else get_group_columns(ds)
    return [LEGACY_PULSE_COORDS.get(str(v), str(v)) for v in names]


def group_defining_coords(ds):
    """The :func:`group_defining_columns` question, asked of a BUILT dataset.

    Needed because re-grouping happens long after import, when the metadata frame
    is gone and only the dataset remains — a reloaded ``.nc`` never had one.

    A candidate is a per-``id`` coord that ``create_xarray_dataset`` stored FROM
    THE METADATA. That provenance is recoverable because that function also
    writes one attr per metadata property column, so "is a per-id coord AND an
    attr key" identifies exactly those, and excludes both the ids
    (``id``/``group``, which are outputs rather than inputs) and every coord a
    later analysis added (``split_minute``, ``pulse_minute``, the rhythmic
    flags), none of which is an attr.

    The same two filters as the metadata version then apply:
    :data:`GROUP_EXCLUDE_COLUMNS` and datetime dtype, so the timing columns do
    not offer themselves as grouping factors.
    """
    # `metadata_coords` is written at import and names every per-id coord that came
    # from the metadata, including those stored under a different name than their
    # column. Prefer it: the attr-key test below cannot see those, because the
    # columns they came from have no attr of their own (see create_xarray_dataset).
    recorded = [str(v) for v in np.atleast_1d(ds.attrs.get("metadata_coords", []))]

    out = []
    for name, coord in ds.coords.items():
        col = str(name)
        if coord.dims != ("id",):
            continue
        if col in GROUP_EXCLUDE_COLUMNS or col == "group":
            continue
        # Falls back to the attr-key test for datasets written before
        # `metadata_coords` existed, so an older .nc still offers what it can.
        if col not in recorded and col not in ds.attrs:
            continue
        if np.issubdtype(coord.dtype, np.datetime64):
            continue
        out.append(col)
    return out


def group_label_text(values):
    """One column's values as they read in a group label: text, with a blank
    cell ("", None, NaN) written "nan". Shared by every label builder, so a blank
    pulse_time reads the same on every page."""
    text = _as_numpy_array(values).astype(str)
    return np.where(np.isin(text, ["", "None"]), "nan", text)


def join_group_labels(columns):
    """Per-fly group labels: each column's values as text, joined with '-'.

    The ONE way a label is built, used by import (create_xarray_dataset) and by
    Redefine groups (regroup_dataset) alike, so the same grouping always gives
    the same labels (BACKLOG 21: the two paths once named one group two ways).
    A blank cell ("", None, NaN) reads "nan", kept explicit so a partially
    annotated fly stays visibly distinct.
    """
    parts = [group_label_text(values) for values in columns]
    label = parts[0]
    for p in parts[1:]:
        label = np.char.add(np.char.add(label, "-"), p)
    return label


def regroup_dataset(ds, group_columns):
    """Re-derive the ``group`` coord on an ALREADY-built dataset from the chosen
    metadata columns (each is stored as a per-id coord). Returns a new dataset with
    the updated ``group`` coord and ``attrs['group_columns']`` — used to re-group a
    reloaded ``.nc`` without re-ingesting the raw monitor files. Columns not present
    as coords are skipped; if none remain, the dataset is returned unchanged."""
    chosen = [c for c in group_columns if c in ds.coords]
    if not chosen:
        return ds
    label = join_group_labels([ds[c].values for c in chosen])
    out = ds.assign_coords(group=("id", _as_numpy_array(label)))
    out.attrs = dict(ds.attrs)
    out.attrs["group_columns"] = list(chosen)
    # `chosen` are coord names, so they are also the new coord-name record. Leaving
    # the Import-time value here made get_group_coord_names — and every "one panel
    # per …" default read through it — describe the grouping from before the regroup.
    out.attrs["group_coord_names"] = list(chosen)
    return out


def create_xarray_dataset(dam_data: pd.DataFrame, metadata: pd.DataFrame, group_columns=None):
    """
    Build an xarray Dataset from activity data and metadata.

    Preserves NaN values for missing time points (NaN = no measurement,
    0 = no activity).  Detects and regularizes time gaps by reindexing
    to a uniform 1-minute grid.

    Supports both relative integer-minute time (after convert_to_relative_time)
    and absolute datetime time.  The dataset attribute 'time_is_relative_minutes'
    records which mode is used.

    Parameters
    ----------
    dam_data : pd.DataFrame
        Activity data; index is either DatetimeIndex or integer minutes.
    metadata : pd.DataFrame
        Must include: id, start_datetime, stop_datetime, file, genotype,
        temperature, first_DD_day. Row ORDER does not matter — the rows are
        matched to ``dam_data``'s columns by ``id`` before any coord is built
        (see the alignment block below); passing them in a different order than
        the activity columns used to mislabel flies silently.

    Returns
    -------
    xr.Dataset or None
        None if the time dimension is empty after processing.
    """
    # ---------------------------------------------------------------------
    # ALIGN metadata TO the activity columns before anything reads either.
    #
    # Every per-fly coord below (id, genotype, start/stop, group, ...) is taken
    # from `metadata` in ROW order, while the activity matrix is taken from
    # `dam_data` in COLUMN order. Those two orders are not the same thing, and
    # when they diverged this function silently attached one fly's metadata to
    # another fly's trace — no error, because the shapes still matched.
    #
    # They diverge routinely: dam_processor builds the activity frame by
    # iterating `unique_combos.sort_values(["Monitor", "start_datetime"])` with
    # Monitor cast to str, so monitor "10" sorts before "2", while the metadata
    # keeps the spreadsheet's (numeric, natural) row order. Any experiment
    # mixing single- and double-digit monitor numbers was affected.
    #
    # Reindexing metadata onto dam_data.columns makes the pairing explicit and
    # order-independent: from here on, row i of metadata IS column i of the
    # activity matrix, by fly id rather than by luck.
    # ---------------------------------------------------------------------
    metadata = normalize_pulse_columns(metadata)
    if "id" not in metadata.columns:
        raise ValueError(
            "metadata must carry an 'id' column to be aligned with the activity "
            "columns. It is built by MetadataProcessor.expand_metadata()."
        )
    # Plain Python strings on both sides: metadata['id'] can arrive as a pandas
    # Arrow-backed string column, which set_index rejects outright (and which
    # _as_numpy_array exists to defuse elsewhere in this module).
    data_ids = [str(c) for c in dam_data.columns]
    meta_ids = [str(v) for v in metadata["id"].tolist()]

    _counts = Counter(meta_ids)
    dup_ids = [i for i, n in _counts.items() if n > 1]
    if dup_ids:
        # With duplicates the reindex below would multiply rows instead of
        # selecting them, so refuse rather than guess which row owns the tube.
        raise ValueError(
            f"metadata contains {len(dup_ids)} duplicated fly id(s), so activity "
            f"columns cannot be matched to metadata rows unambiguously: "
            f"{', '.join(dup_ids[:10])}{' ...' if len(dup_ids) > 10 else ''}. "
            f"Overlapping region_id ranges on the same Monitor+start_datetime are "
            f"the usual cause."
        )

    _meta_id_set = set(meta_ids)
    missing_meta = [i for i in data_ids if i not in _meta_id_set]
    if missing_meta:
        raise ValueError(
            f"{len(missing_meta)} activity column(s) have no metadata row: "
            f"{', '.join(missing_meta[:10])}"
            f"{' ...' if len(missing_meta) > 10 else ''}."
        )

    _data_id_set = set(data_ids)
    extra_meta = [i for i in meta_ids if i not in _data_id_set]
    if extra_meta:
        # No activity column exists for these, so they cannot become flies. Loud,
        # because the flies the user asked for are not all here.
        print(
            f"\nWARNING: {len(extra_meta)} metadata row(s) have no activity data and "
            f"are dropped from the dataset: {', '.join(extra_meta[:10])}"
            f"{' ...' if len(extra_meta) > 10 else ''}."
        )

    metadata = metadata.set_index(pd.Index(meta_ids)).loc[data_ids].reset_index(drop=True)

    # The light-pulse columns are excluded here (and attached as explicit coords
    # below) because a blank cell — an unpulsed control cohort — makes their unique
    # list a mix of strings/numbers and NaN, which NetCDF cannot serialize as an
    # attribute. The per-fly coordinate is the durable record either way.
    # `Monitor` is KEPT as a per-fly coord: a monitor is a physical device and
    # monitor-level effects are a real thing to look for, so it has to be groupable.
    # `region_id` stays out — it separates individual flies, which is what the `id`
    # coord already does, so as a grouping factor it would just be "one fly per
    # group". The pulse pair is excluded here only because their values (text and
    # blanks, numbers and NaN) cannot be netCDF attrs; they are attached below.
    exclude_columns = [
        "file",
        "region_id",
        "id",
        "pulse_time",
        "pulse_duration_min",
    ]
    properties = [col for col in metadata.columns.tolist() if col not in exclude_columns]
    attrs = {col: metadata[col].unique().tolist() for col in properties}

    # Detect time representation
    is_relative_time = not isinstance(dam_data.index, pd.DatetimeIndex)

    if is_relative_time:
        print("\n--- Using relative integer-minute time coordinates ---")
        time_values = dam_data.index.values
        expected_index = np.arange(time_values[0], time_values[-1] + 1)

        if len(expected_index) != len(time_values):
            print(f"Reindexing to fill {len(expected_index) - len(time_values)} gaps with NaN")
            dam_data = dam_data.reindex(index=expected_index)
            dam_data.index.name = "time"
            attrs["time_regularized"] = 1
            attrs["gaps_filled"] = len(expected_index) - len(time_values)
            attrs["gap_fill_value"] = "NaN"
        else:
            attrs["time_regularized"] = 0
            attrs["gaps_filled"] = 0
        attrs["time_is_relative_minutes"] = 1

    else:
        # Absolute datetime path — detect and fill gaps
        print("\n--- Checking for time gaps ---")
        datetime_original = dam_data.index
        time_diffs = pd.Series(datetime_original).diff().dropna()
        expected_diff = pd.Timedelta(minutes=1)
        gaps = time_diffs[time_diffs > expected_diff * 1.5]

        if len(gaps) > 0:
            total_gap_minutes = gaps.sum().total_seconds() / 60
            missing_percent = (
                total_gap_minutes
                / ((datetime_original[-1] - datetime_original[0]).total_seconds() / 60)
            ) * 100
            print(f"Detected {len(gaps)} gaps ({missing_percent:.2f}% missing)")

        first_time = datetime_original[0]
        last_time = datetime_original[-1]
        time_index = pd.date_range(start=first_time, end=last_time, freq="1min")

        if len(time_index) != len(datetime_original):
            print(
                f"Reindexing to regular 1-minute intervals: {len(datetime_original)} → {len(time_index)} points"
            )
            dam_data = dam_data.reindex(index=time_index)
            attrs["time_regularized"] = 1
            attrs["gaps_filled"] = len(time_index) - len(datetime_original)
            attrs["gap_fill_value"] = "NaN"
        else:
            attrs["time_regularized"] = 0
            attrs["gaps_filled"] = 0
        attrs["time_is_relative_minutes"] = 0

    # Keep as float32 to preserve NaN (zero means no activity, NaN means no data)
    activity_values = dam_data.values.astype("float32")
    datetime_idx = dam_data.index
    ids = dam_data.columns

    assert activity_values.shape == (len(datetime_idx), len(ids)), (
        f"Activity data shape {activity_values.shape} doesn't match expected ({len(datetime_idx)}, {len(ids)})"
    )

    data_vars = {"activity": (["time", "id"], activity_values)}
    # All coords go through _as_numpy_array so pandas Arrow/string dtypes never
    # land in the Dataset (xarray cannot .sel/.isel ArrowStringArray).
    coords = {
        "id": ("id", _as_numpy_array(metadata["id"])),
        "time": ("time", _as_numpy_array(dam_data.index)),
        "start_datetime": ("id", _as_numpy_array(metadata["start_datetime"])),
        "stop_datetime": ("id", _as_numpy_array(metadata["stop_datetime"])),
    }
    if "file" in metadata.columns:
        coords["file"] = ("id", _as_numpy_array(metadata["file"]))
    coords["genotype"] = ("id", _as_numpy_array(metadata["genotype"]))
    if "first_DD_day" in metadata.columns:
        coords["first_DD_day"] = ("id", _as_numpy_array(metadata["first_DD_day"]))
    if "pulse_time" in metadata.columns:
        # Stored as the metadata wrote it (BACKLOG 21): "ZT15" and "zt15" stay
        # distinct, because that is the owner's choice to make. Each cell is still
        # parsed here, so an unreadable one fails at import rather than in an
        # analysis later; the hour itself is parsed again when needed
        # (pulse_zt_hours). A blank (unpulsed) cell is "", which netCDF can store.
        #
        # A pulse written as a date-time — the same format as start_datetime — is
        # matched to ZT from the fly's own start, which is ZT0, so the day and the
        # time of the pulse are both known. The date-time itself goes in
        # `pulse_datetime` (what pulse_minute is derived from), and pulse_time holds
        # the ZT it resolves to ("ZT21"), so grouping and the PRC's x axis read the
        # same whichever way the pulse was written.
        _starts = dam_processor.parse_metadata_datetimes(metadata["start_datetime"]).to_numpy()
        _pulse_text, _pulse_dt = [], []
        for _v, _start in zip(metadata["pulse_time"].to_numpy(), _starts):
            _ts = _pulse_datetime(_v)
            if _ts is None:
                _text = "" if (_v is None or (isinstance(_v, float) and np.isnan(_v))) else str(_v)
                _parse_zt_hour(_text)
                _pulse_text.append(_text)
                _pulse_dt.append(np.datetime64("NaT", "ns"))
                continue
            _minutes = round((_ts - pd.Timestamp(_start)).total_seconds() / 60.0)
            if _minutes < 0:
                raise ValueError(
                    f"pulse_time {_v!r} is before that row's start_datetime "
                    f"({pd.Timestamp(_start)}). The pulse must fall within the recording."
                )
            _pulse_text.append(f"ZT{(_minutes % 1440) / 60:g}")
            _pulse_dt.append(_ts.to_datetime64().astype("datetime64[ns]"))
        coords["pulse_time"] = ("id", _as_numpy_array(np.array(_pulse_text, dtype=object)))
        if not np.isnat(np.array(_pulse_dt, dtype="datetime64[ns]")).all():
            coords["pulse_datetime"] = ("id", np.array(_pulse_dt, dtype="datetime64[ns]"))
    if "pulse_duration_min" in metadata.columns:
        coords["pulse_duration_min"] = (
            "id",
            np.asarray(metadata["pulse_duration_min"].to_numpy(), dtype="float32"),
        )

    # Add all remaining metadata columns as per-fly coordinates
    for col in properties:
        coords[col] = ("id", _as_numpy_array(metadata.set_index("id")[col]))

    # Which per-id coords came FROM THE METADATA.
    #
    # Not recoverable from the attrs. ``group_defining_coords`` identifies
    # metadata coords by "is a per-id coord AND an attr key", and the pulse columns
    # deliberately have no attr: their unique values mix strings, numbers and the NaN
    # of an unpulsed cohort, which NetCDF cannot serialize. A flat list of coord
    # names can be serialized, so the provenance is recorded directly instead.
    _meta_coords = list(properties)
    for _c in ("genotype", "pulse_time", "pulse_duration_min"):
        if _c in coords and _c not in _meta_coords:
            _meta_coords.append(_c)
    attrs["metadata_coords"] = sorted(_meta_coords)

    # Combined group label for group-level analysis. ``group_columns`` chooses which
    # metadata factors define the comparison group; when None it is genotype, as
    # on the Import page. The chosen columns are recorded in attrs so the
    # grouping is persistent and re-derivable.
    if group_columns:
        chosen = [c for c in group_columns if c in metadata.columns]
    else:
        chosen = [c for c in ("genotype",) if c in metadata.columns]
    if chosen:
        # From the coords just built, by the same function Redefine groups uses,
        # so the labels cannot depend on which path made them (BACKLOG 21).
        coords["group"] = (
            "id",
            _as_numpy_array(
                join_group_labels(
                    [coords[c][1] if c in coords else metadata[c].to_numpy() for c in chosen]
                )
            ),
        )
        attrs["group_columns"] = list(chosen)
        # Kept beside group_columns for the datasets and readers that predate
        # every column having its own coord name; the two are now always equal.
        attrs["group_coord_names"] = list(chosen)

    ds = xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)

    if ds.time.size == 0:
        return None

    # Ensure the time coordinate is contiguous after dataset creation
    if is_relative_time:
        first_t = int(ds.time.values[0])
        last_t = int(ds.time.values[-1])
        ds = ds.assign_coords(time=np.arange(first_t, last_t + 1))
    else:
        first_time_str = pd.to_datetime(ds.time.values[0]).strftime("%Y-%m-%d %H:%M:%S")
        last_time_str = pd.to_datetime(ds.time.values[-1]).strftime("%Y-%m-%d %H:%M:%S")
        time_index = pd.date_range(start=first_time_str, end=last_time_str, freq="min")
        ds = ds.assign_coords(time=time_index)

    return ensure_numpy_backed(ds)


def _compute_moving(ds, force=False):
    """
    Add the 'moving' variable to a dataset (1=active, 0=immobile, -1=missing data).

    E1 guard (2026-06-30): when it (re)computes, it does so on a COPY — it never
    mutates the caller's Dataset in place (a stale 'moving' silently carried into a
    re-curation could otherwise mask a death; see tests/test_curation.py).
    ``force=True`` recomputes 'moving' from the CURRENT activity even if a (possibly
    stale) 'moving' already exists; the default keeps the cheap no-op for the common
    repeat-call case where the existing 'moving' is known good.
    """
    if "moving" in ds.data_vars and not force:
        return ds
    moving = xr.where(ds["activity"].isnull(), -1, (ds["activity"] > 0).astype(int))
    ds = ds.copy()
    ds["moving"] = moving.astype(np.int8)
    return ds


def _centered_rolling_mean(values, window, block=256):
    """``rolling(time=window, center=True, min_periods=1).mean()`` along axis 0.

    ``values`` is (time, fly) with NaN for missing. Computed from running sums —
    one pass, whatever the window — where xarray without bottleneck sums every
    window afresh: for a 24 h window on a large experiment that was ~70 billion
    additions and nearly all of curation's time. Same window placement as
    xarray's centring (for even windows too); on 0/1 movement data the sums are
    exact integers, so the result equals xarray's bit for bit. Worked a block of
    flies at a time so the running-sum arrays stay small.
    """
    n_time, n_flies = values.shape
    out = np.empty((n_time, n_flies), dtype=np.float64)
    idx = np.arange(n_time)
    lo = np.clip(idx - window // 2, 0, n_time)
    hi = np.clip(idx - window // 2 + window, 0, n_time)
    for b in range(0, n_flies, block):
        x = values[:, b : b + block].astype(np.float64)
        valid = ~np.isnan(x)
        csum = np.zeros((n_time + 1, x.shape[1]))
        np.cumsum(np.where(valid, x, 0.0), axis=0, out=csum[1:])
        ccount = np.zeros((n_time + 1, x.shape[1]))
        np.cumsum(valid, axis=0, out=ccount[1:])
        total = csum[hi] - csum[lo]
        count = ccount[hi] - ccount[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, b : b + block] = np.where(count >= 1, total / count, np.nan)
    return out


#: The data variables an import produces. Everything else on a dataset was
#: computed from them by some analysis.
RAW_DATA_VARS = ("activity",)
#: Prefixes of the coords and attrs that analyses write (period, sleep,
#: sleep deprivation, phase shift, and the preprocessing they record). "hmm_"
#: stays so HMM results on datasets saved by earlier versions are cleared too.
ANALYSIS_PREFIXES = (
    "cwt_",
    "ls_",
    "ac_",
    "mesa_",
    "hmm_",
    "sd_",
    "phase_shift_",
    "sleep_",
    "prep_",
)
# large_components_omitted: once every result is gone, no large one is "left out".
_ANALYSIS_ATTRS = ("preprocess_config", "phase_used", "large_components_omitted")


def drop_analysis_outputs(ds):
    """``ds`` with every analysis result removed, and the names of what went.

    Keeps the imported ``activity``, the metadata coords and the curation / split
    settings; drops every other data variable (``moving``, ``sleep``, period
    estimates and spectra, sleep masks, …), the coords and attrs analyses write,
    and any dimension only those results used.

    Curation calls this first. Results computed on uncurated flies describe flies
    that curation then trims or removes, so they cannot be kept — and the extra
    axes some of them carry (a period axis on the spectra) would otherwise be
    broadcast against every fly and minute when the alive mask is applied, which
    is how re-curating after period analysis asked for a 100 GB array.
    """
    dropped = [str(v) for v in ds.data_vars if v not in RAW_DATA_VARS]
    out = ds.drop_vars(dropped)
    coords = [
        str(c)
        for c in out.coords
        if str(c).startswith(ANALYSIS_PREFIXES)
        or not set(out[c].dims) <= {"id", "time"}
    ]
    out = out.drop_vars(coords)
    attrs = [
        str(k)
        for k in out.attrs
        if str(k).startswith(ANALYSIS_PREFIXES) or k in _ANALYSIS_ATTRS
    ]
    out.attrs = {k: v for k, v in out.attrs.items() if k not in attrs}
    return out, dropped + coords + attrs


def drop_outputs_with_prefix(ds, prefixes):
    """``ds`` without anything an analysis wrote under ``prefixes``: its data
    variables, coords, attrs and the tables ``result_tables`` stores (whose
    variables and row dimensions share the prefix).

    The one way an analysis clears its previous result before storing a new one
    (ARCHITECTURE rule 7), and the way an upstream step clears the results that
    depend on it (rule 8) — e.g. re-detecting sleep drops the sleep-deprivation
    result computed from the old masks.
    """
    prefixes = tuple(prefixes)
    names = [str(v) for v in ds.variables if str(v).startswith(prefixes)]
    out = ds.drop_vars(names) if names else ds
    attrs = {k: v for k, v in out.attrs.items() if not str(k).startswith(prefixes)}
    if len(attrs) != len(out.attrs):
        out = out.copy()
        out.attrs = attrs
    return out


def curate_dead_animals(
    data,
    mov_column="moving",
    t_column="time",
    time_window=24,
    prop_immobile=0.01,
    resolution=1,
    min_alive_days=2,
    progress_callback=None,
):
    """
    Identify and separate dead animals from the dataset.

    Computes the 'moving' variable automatically if not already present.

    Uses a rolling window to find the last time point at which a fly's
    activity exceeds a minimum threshold.  Flies that never exceed it,
    or that only exceed it for fewer than min_alive_days days, are
    classified as dead.

    Parameters
    ----------
    data : xr.Dataset
    mov_column : str
        Variable name for movement data (default 'moving').
    t_column : str
        Coordinate name for time (default 'time').
    time_window : int
        Rolling window size in hours (default 24).
    prop_immobile : float
        Activity threshold; values below this are "inactive" (default 0.01).
    resolution : int
        Data resolution in minutes per sample (default 1).
    min_alive_days : int
        Flies alive for fewer days are excluded (default 2).
    progress_callback : callable, optional
        Called as callback(completed, total).

    Returns
    -------
    tuple : (live_data, dead_data, error_ids, success_ids,
             total_before, total_after, removed_count,
             unchanged_count, trimmed_count)
    """
    # Analyses run before curation describe flies curation is about to trim or
    # remove: drop them (see drop_analysis_outputs) before the alive mask is applied.
    data, _ = drop_analysis_outputs(data)
    # Compute 'moving' from the CURRENT activity (force=True): never trust a stale
    # 'moving' carried in (E1 guard) — a re-curation must re-derive it or it could
    # mask a death. _compute_moving copies, so `data` (the caller's) is not mutated.
    data = _compute_moving(data, force=True)

    if mov_column not in data.data_vars:
        raise KeyError(f"The movement column {mov_column} is not in the dataset")
    if t_column not in data.coords:
        raise KeyError(f"The time column {t_column} is not in the dataset")

    # Every fly at once. The rule is the same as ever, per fly: a rolling mean of
    # movement (missing minutes excluded) over ``time_window`` hours; the fly's
    # last active time is the last minute that mean exceeds ``prop_immobile``; it
    # is alive up to then. It used to run one fly at a time — a .sel, a rolling
    # mean and a lookup per fly, then a concat of them all — which on thousands
    # of flies was minutes of work for what is one rolling mean and one
    # reduction over the whole array.
    window_size = int(time_window * 60 / resolution)
    mov_values = data[mov_column].transpose(t_column, "id").values
    is_missing = mov_values == -1
    # -1 = missing, excluded from the mean
    mov_float = np.where(is_missing, np.nan, mov_values.astype(float))
    rolling = _centered_rolling_mean(mov_float, window_size)
    t = data[t_column].values
    n_time, n_flies = rolling.shape

    valid = rolling > prop_immobile  # NaN compares False, as the where() did
    has_valid = valid.any(axis=0)
    # Index of each fly's last valid minute (time is ascending).
    last_valid_idx = n_time - 1 - valid[::-1].argmax(axis=0)
    last_active = t[last_valid_idx]
    # The last minute that is not missing, or the end of the axis if all are.
    has_data = (~is_missing).any(axis=0)
    last_data_idx = np.where(has_data, n_time - 1 - (~is_missing)[::-1].argmax(axis=0), n_time - 1)
    last_data_time = t[last_data_idx]

    is_alive = np.zeros((n_time, n_flies), dtype=np.int8)
    for j in range(n_flies):
        miss = is_missing[:, j]
        if not has_valid[j]:
            # Never active: dead throughout, missing minutes marked -1.
            is_alive[miss, j] = -1
            continue
        la = last_active[j]
        # Compare against the last non-missing time point, not the absolute end
        # of the time axis. Trailing NaN (monitor stopped, incomplete bins)
        # should not cause a fly to be marked dead.
        if la >= last_data_time[j]:
            is_alive[:, j] = 1
        else:
            is_alive[:, j] = t <= la
        # Exclude flies alive for fewer than min_alive_days
        time_diff = la - t.min()
        # Timedelta checked FIRST: numpy's timedelta64 subclasses its integer
        # types, so the minutes branch would take it and divide nanoseconds by
        # 1440. (The per-fly version crashed on a datetime axis instead.)
        if isinstance(time_diff, (np.timedelta64, pd.Timedelta, datetime.timedelta)):
            alive_duration = pd.Timedelta(time_diff) / pd.Timedelta(days=1)
        else:
            alive_duration = float(time_diff) / (60 * 24)  # minutes → days
        if alive_duration < min_alive_days:
            is_alive[:, j] = 0
            is_alive[miss, j] = -1
        else:
            # Only flag missing samples AFTER last_active as -1, so missing
            # samples within the live window [0, last_active] stay is_alive=1
            # and the front of a living fly's recording isn't dropped by
            # `results.where(is_alive == 1, drop=True)`.
            is_alive[miss & (t > la), j] = -1

    if progress_callback:
        progress_callback(n_flies, n_flies)

    results = data.assign(is_alive=(("id", t_column), is_alive.T))

    live_data = results.where(results.is_alive == 1, drop=True)
    dead_data = results.where(results.is_alive == 0, drop=True)

    total_before = len(data["id"])
    total_after = len(live_data["id"])
    removed_count = total_before - total_after
    unchanged_count = len(results.where(results.is_alive.all("time"), drop=True)["id"])
    trimmed_count = total_after - unchanged_count
    success_ids = live_data["id"].to_series().to_list()

    # Record curation parameters for reproducibility
    live_data.attrs["curation_time_window_hours"] = time_window
    live_data.attrs["curation_prop_immobile_threshold"] = prop_immobile
    live_data.attrs["curation_min_alive_days"] = min_alive_days
    live_data.attrs["curation_resolution_minutes"] = resolution

    return (
        live_data,
        dead_data,
        [],
        success_ids,
        total_before,
        total_after,
        removed_count,
        unchanged_count,
        trimmed_count,
    )


def _longest_continuous_segment(activity_1d, time_vals, gap_threshold_minutes=60):
    """
    Find the longest stretch of non-NaN data for a single fly.

    A "gap" is any run of consecutive NaN values whose duration exceeds
    *gap_threshold_minutes*.  Short NaN runs (≤ threshold) are tolerated
    and considered part of the surrounding segment.

    Parameters
    ----------
    activity_1d : np.ndarray
        1-D activity array (one fly).
    time_vals : np.ndarray
        Corresponding time coordinate values (integer minutes or datetime64).
    gap_threshold_minutes : float
        Minimum NaN run duration (minutes) to be treated as a real gap.

    Returns
    -------
    (start_idx, end_idx) : tuple of int
        Indices into the arrays bounding the longest segment (inclusive).
        Returns (0, len-1) if no qualifying gaps are found.
    """
    n = len(activity_1d)
    if n == 0:
        return (0, 0)

    is_valid = np.isfinite(activity_1d)

    # Convert time to minutes-from-start for duration calculations
    if np.issubdtype(time_vals.dtype, np.datetime64):
        t_min = (time_vals - time_vals[0]) / np.timedelta64(1, "m")
    else:
        t_min = time_vals.astype(float) - float(time_vals[0])

    # Find gap boundaries: transitions from valid→NaN and NaN→valid
    # A gap is a contiguous block of NaN longer than the threshold
    gap_starts = []  # index where a qualifying gap begins
    gap_ends = []  # index where the gap ends (first valid after gap)

    i = 0
    while i < n:
        if not is_valid[i]:
            # Start of a NaN run
            j = i
            while j < n and not is_valid[j]:
                j += 1
            # Duration of this NaN run
            run_end = min(j, n - 1)
            duration = t_min[run_end] - t_min[i]
            if duration >= gap_threshold_minutes:
                gap_starts.append(i)
                gap_ends.append(j)
            i = j
        else:
            i += 1

    if not gap_starts:
        # No qualifying gaps — the whole recording is one segment
        return (0, n - 1)

    # Build segment list: data between (and around) the gaps
    segments = []
    # Before first gap
    if gap_starts[0] > 0:
        segments.append((0, gap_starts[0] - 1))
    # Between consecutive gaps
    for k in range(len(gap_starts)):
        seg_start = gap_ends[k]
        seg_end = gap_starts[k + 1] - 1 if k + 1 < len(gap_starts) else n - 1
        if seg_start <= seg_end:
            segments.append((seg_start, seg_end))

    if not segments:
        return (0, n - 1)

    # Pick the longest by duration (not index count, in case of uneven sampling)
    best = max(segments, key=lambda s: t_min[s[1]] - t_min[s[0]])
    return best


def _select_longest_segments(ds, gap_threshold_minutes=60):
    """
    For each fly, find the longest continuous segment and NaN-mask
    activity outside that segment.  Trims the shared time axis to
    remove any timepoints where ALL flies are NaN.

    Parameters
    ----------
    ds : xr.Dataset
        Phase-split dataset (LD or DD).
    gap_threshold_minutes : float
        Minimum NaN run to be considered a real gap.

    Returns
    -------
    ds : xr.Dataset
        Dataset with non-longest segments masked out.
    segment_info : list of dict
        Per-fly segment metadata (fly_id, segment_duration_days,
        n_gaps, original_duration_days).
    """
    fly_ids = ds["id"].values
    time_vals = ds["time"].values
    activity = ds["activity"].values  # shape: (time, id)
    segment_info = []

    for fly_idx, fid in enumerate(fly_ids):
        fly_act = activity[:, fly_idx]

        # Duration of full phase for this fly (before gap trimming)
        valid_mask = np.isfinite(fly_act)
        if valid_mask.any():
            if np.issubdtype(time_vals.dtype, np.datetime64):
                orig_dur = (
                    (time_vals[valid_mask][-1] - time_vals[valid_mask][0])
                    / np.timedelta64(1, "s")
                    / 86400.0
                )
            else:
                orig_dur = (
                    float(time_vals[valid_mask][-1]) - float(time_vals[valid_mask][0])
                ) / 1440.0
        else:
            orig_dur = 0.0

        start_idx, end_idx = _longest_continuous_segment(fly_act, time_vals, gap_threshold_minutes)

        if np.issubdtype(time_vals.dtype, np.datetime64):
            seg_dur = (time_vals[end_idx] - time_vals[start_idx]) / np.timedelta64(1, "s") / 86400.0
        else:
            seg_dur = (float(time_vals[end_idx]) - float(time_vals[start_idx])) / 1440.0

        # NaN-mask everything outside the longest segment
        fly_act[:start_idx] = np.nan
        if end_idx + 1 < len(fly_act):
            fly_act[end_idx + 1 :] = np.nan

        segment_info.append(
            {
                "fly_id": fid,
                "segment_duration_days": round(seg_dur, 2),
                "original_duration_days": round(orig_dur, 2),
                "segment_start_idx": int(start_idx),
                "segment_end_idx": int(end_idx),
            }
        )

    # Write modified activity back
    ds["activity"].values = activity

    # Also mask every other per-fly time series consistently.
    #
    # BY DIMENSION NAME, not by axis position. This loop used to index
    # `arr[:start, fly_idx]`, i.e. [time, fly] — but dimension order is NOT
    # uniform here: `activity` and `moving` are (time, id) while the sleep masks
    # are (id, time). For those, [time, fly] blanked the wrong axis entirely:
    # the trimmed fly kept the out-of-segment data the trim exists to discard,
    # every OTHER fly picked up a spurious sentinel at low time indices, and the
    # tail branch compared a time index against `arr.shape[0]` (= n_id), so the
    # post-gap tail was never masked at all. Building one boolean `keep` over
    # ("id", "time") and letting xarray broadcast it makes the dim order
    # irrelevant, which is the whole point of labelled arrays.
    keep = xr.DataArray(
        np.ones((ds.sizes["id"], ds.sizes["time"]), dtype=bool),
        dims=("id", "time"),
        coords={"id": ds["id"], "time": ds["time"]},
    )
    for fly_idx, info in enumerate(segment_info):
        keep[fly_idx, : info["segment_start_idx"]] = False
        keep[fly_idx, info["segment_end_idx"] + 1 :] = False

    for var in ds.data_vars:
        if var == "activity":
            continue
        if "time" in ds[var].dims and "id" in ds[var].dims:
            da = ds[var]
            # Each dtype keeps its own missing marker, so nothing is upcast.
            # Integer (id, time) vars in this codebase are the sleep masks, whose
            # documented no-data sentinel is -1 (§2a: never 0, which is a real
            # value). Previously they were cast to float to hold NaN and then
            # cast back by export_helpers.phase_slice — a round trip that only
            # existed because this function could not express "missing" for an
            # int. astype() restores the dtype after xr.where, which promotes.
            sentinel = -1 if np.issubdtype(da.dtype, np.integer) else np.nan
            ds[var] = xr.where(keep, da, sentinel).astype(da.dtype).transpose(*da.dims)

    # Trim shared time axis: drop timepoints where ALL flies are NaN
    any_valid = np.any(np.isfinite(ds["activity"].values), axis=1)
    if not np.all(any_valid):
        valid_times = ds["time"].values[any_valid]
        ds = ds.sel(time=np.isin(ds["time"].values, valid_times))

    # Record gap threshold used
    ds.attrs["gap_threshold_minutes"] = gap_threshold_minutes

    return ds, segment_info


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Derive-on-demand phase selection (Stage-1 refactor)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# The legacy `split_xarray_dataset` physically slices the dataset into separate
# LD/DD copies, re-zeros time, and — on heterogeneous per-fly boundaries — falls
# back to conservative *global* bounds that DELETE the ragged region (data loss).
# These two helpers replace that model with a single whole dataset that carries a
# per-`id` boundary coordinate (`split_minute`) and one selector that derives a
# NaN-masked phase VIEW on demand. No physical separation, no re-normalization,
# no global-bounds collapse → no data loss on mixed-boundary cohorts.


def _derive_split_minute(ds):
    """Compute the per-`id` LD→DD boundary in the dataset's relative-minute units.

    boundary[id] = round((first_DD_day[id] - start_datetime[id]) / 1 minute)

    Requires the per-fly ``first_DD_day`` and ``start_datetime`` coordinates and a
    relative-minute time axis (``ds.attrs['time_is_relative_minutes'] == 1``).
    Returns an ``int32`` numpy array aligned to ``ds['id']``.
    """
    if "first_DD_day" not in ds.coords:
        raise ValueError("Cannot derive 'split_minute': dataset has no 'first_DD_day' coordinate.")
    if "start_datetime" not in ds.coords:
        raise ValueError(
            "Cannot derive 'split_minute': dataset has no 'start_datetime' coordinate."
        )
    if ds.attrs.get("time_is_relative_minutes", 0) != 1:
        raise ValueError(
            "add_phase_metadata/select_phase require a relative-integer-minute time "
            "axis (attrs['time_is_relative_minutes'] == 1). The current dataset uses "
            "absolute datetime time; convert with convert_to_relative_time first."
        )

    start_dts = ds["start_datetime"].values.astype("datetime64[s]")
    dd_dts = ds["first_DD_day"].values.astype("datetime64[s]")
    minutes = (dd_dts - start_dts) / np.timedelta64(1, "s") / 60.0
    # round() then cast — round((dd - start)/1min) is the spec.
    return np.rint(minutes).astype(np.int32)


def add_phase_metadata(ds):
    """Attach a per-`id` ``split_minute`` boundary coordinate to ``ds`` (idempotent).

    ``split_minute`` is the per-fly LD→DD boundary expressed in the dataset's
    relative-minute time units = ``round((first_DD_day - start_datetime) / 1 min)``,
    stored as an ``int32`` coordinate aligned to the ``id`` dimension. This is the
    lossless, single source of truth for phase membership — it round-trips through
    NetCDF as a coordinate (the loader's attr-datetime restore is buggy, so phase
    metadata must NOT live in attrs).

    Kept intentionally tiny: only the per-`id` boundary is stored. The big
    ``(id, time)`` phase mask is never materialized — it is derived on demand by
    :func:`select_phase`.

    Parameters
    ----------
    ds : xr.Dataset
        Whole (unsplit) dataset on a relative-minute time axis, carrying the
        per-fly ``first_DD_day`` and ``start_datetime`` coordinates.

    Returns
    -------
    xr.Dataset
        The same dataset with a ``split_minute`` ``(id,)`` coordinate. Idempotent:
        recomputes and overwrites if already present (cheap; keeps it consistent
        with the current ``first_DD_day``/``start_datetime``).

    Raises
    ------
    ValueError
        If ``first_DD_day`` / ``start_datetime`` are absent, or the time axis is
        not relative-integer-minute.
    """
    split_minute = _derive_split_minute(ds)
    return ds.assign_coords(split_minute=("id", split_minute))


def dd_onset_days(ds):
    """The distinct days of the recording on which flies are released into DD.

    ``[3]`` for one cohort released on day 3; ``[]`` when the dataset carries no
    boundary at all. **More than one entry is the signature of a combined dataset**
    — two runs whose boxes went into DD on different days of their own recordings.
    That matters wherever days have to be counted from the release rather than from
    each fly's own start: at the same day index two such cohorts have been
    free-running for different numbers of days, and the difference between them
    picks up roughly ``24 - tau`` of drift per day of offset.

    Lives here, beside :func:`add_phase_metadata`, because it is a question about
    the dataset's phase metadata rather than about any one page — it is derived
    from the per-fly ``split_minute``, attached from ``first_DD_day`` if it has not
    been already. Returns ``[]`` rather than raising when the dataset cannot
    answer, since every caller so far treats "no boundary" as a normal state.
    """
    if "split_minute" not in ds.coords and "first_DD_day" not in ds.coords:
        return []
    try:
        split = (
            ds["split_minute"].values
            if "split_minute" in ds.coords
            else add_phase_metadata(ds)["split_minute"].values
        )
    except Exception:
        return []
    vals = np.asarray(split, dtype=float)
    vals = vals[np.isfinite(vals)]
    return sorted({int(round(v / 1440.0)) for v in vals})


def _derive_pulse_minute(ds):
    """Compute the per-`id` light-pulse onset in the dataset's relative-minute units.

    The pulse is written in the metadata in the same format as ``start_datetime``,
    and ``start_datetime`` is the fly's ZT0, so the pulse's minute is simply::

        pulse[id] = round((pulse_datetime[id] - start_datetime[id]) / 1 min)

    which fixes both the day and the ZT of the pulse — import keeps that
    date-time in the ``pulse_datetime`` coordinate.

    The older ZT-hour shorthand (``pulse_time`` ``ZT15``, no date) is still read.
    It assumes the protocol's pulse on the LAST ENTRAINED DAY, immediately before
    release into DD, i.e. the day whose ZT0 is one day before ``first_DD_day``::

        pulse[id] = split_minute[id] - 1440 + pulse_zt_hours(ds)[id] * 60

    Example (the lab's own): ``first_DD_day`` 6/23 09:00 with ``start_datetime``
    6/20 09:00 gives ``split_minute`` 4320, so ZT15 resolves to minute 3780 — 9 h
    before the DD boundary, i.e. the next ZT0 is the first full DD day.

    Returns ``float32``, not ``int32``: ``pulse_time`` is legitimately blank for an
    unpulsed control cohort and that "no pulse" state must survive as NaN. An integer
    sentinel would read as a real minute to any caller that forgot to check.
    """
    if "pulse_time" not in ds.coords:
        raise ValueError(
            "Cannot derive 'pulse_minute': dataset has no light-pulse columns. Add "
            "'pulse_datetime' (the pulse's date and time, in the same format as "
            "start_datetime) and 'pulse_duration' to the metadata (see "
            "example_data/metadata_light_pulse.xlsx) and reload the dataset."
        )
    if ds.attrs.get("time_is_relative_minutes", 0) != 1:
        raise ValueError(
            "add_pulse_metadata requires a relative-integer-minute time axis "
            "(attrs['time_is_relative_minutes'] == 1). The current dataset uses absolute "
            "datetime time; convert with convert_to_relative_time first."
        )

    out = np.full(ds["id"].size, np.nan)
    dated = np.zeros(ds["id"].size, dtype=bool)
    if "pulse_datetime" in ds.coords:
        pulse_dts = ds["pulse_datetime"].values.astype("datetime64[s]")
        dated = ~np.isnat(pulse_dts)
        start_dts = ds["start_datetime"].values.astype("datetime64[s]")
        minutes = (pulse_dts - start_dts) / np.timedelta64(1, "s") / 60.0
        out[dated] = np.rint(minutes[dated])

    zt = pulse_zt_hours(ds)
    by_zt = ~dated & np.isfinite(zt)
    if by_zt.any():
        if "split_minute" not in ds.coords:
            if "first_DD_day" not in ds.coords:
                raise ValueError(
                    "Cannot derive 'pulse_minute': a pulse given as a ZT hour alone is "
                    "anchored to the LD-DD boundary, so the metadata also needs a "
                    "'first_DD_day' column. Or use a pulse_datetime column, a date and time in "
                    "the same format as start_datetime."
                )
            ds = add_phase_metadata(ds)
        split = np.asarray(ds["split_minute"].values, dtype="float64")
        out[by_zt] = np.rint(split[by_zt] - 1440.0 + zt[by_zt] * 60.0)
    return out.astype(np.float32)


def add_pulse_metadata(ds):
    """Attach per-`id` light-pulse coordinates to ``ds`` (idempotent).

    Adds ``pulse_minute`` (float32, NaN where a cohort received no pulse), and
    ``pulse_duration_min`` all-NaN when the metadata had no such column (NaN means
    "duration unrecorded"; callers treat that as an instantaneous pulse). Structured exactly like
    :func:`add_phase_metadata`: the value lives in a coordinate (which round-trips
    through NetCDF losslessly) rather than in attrs.

    Raises
    ------
    ValueError
        If ``pulse_time`` / ``first_DD_day`` are absent, or the time axis is not
        relative-integer-minute.
    """
    pulse_minute = _derive_pulse_minute(ds)
    out = ds.assign_coords(pulse_minute=("id", pulse_minute))
    if "pulse_duration_min" in ds.coords:
        return out
    return out.assign_coords(pulse_duration_min=("id", np.full(ds["id"].size, np.nan, dtype="float32")))


def select_phase(ds, phase="auto", discard_first_dd_day=False):
    """Return a per-fly NaN-masked phase VIEW of the WHOLE dataset (derive-on-demand).

    This is the one core selector for LD/DD phase. Unlike the legacy
    :func:`split_xarray_dataset`, it never physically slices, never re-normalizes
    time, and never collapses heterogeneous per-fly boundaries to global bounds.
    It returns the full time axis with the out-of-phase cells of every
    ``(id, time)`` data_var masked to **NaN**, honoring each fly's own boundary.

    Phase resolution
    ----------------
    - ``"auto"`` → ``"DD"`` if a boundary is derivable (``first_DD_day`` or an
      existing ``split_minute`` present), else ``"both"``.
    - ``"DD"`` / ``"LD"`` on a WHOLE/unsplit dataset (canonical phase ``'full'``) →
      that phase, **re-derived** from ``split_minute`` and masked. There is no
      *silent* "already split, pass through" on a full dataset.
    - ``"DD"`` / ``"LD"`` on a dataset **already stamped a single phase** (LD/DD —
      the B4 guard): if it IS the requested phase, return it as-is (safe no-op, no
      re-derive/re-mask — re-masking a physically-sliced, re-zeroed object was the
      Stage-1 foot-gun that dropped the first epoch); if a DIFFERENT phase is
      requested, **raise** (that epoch isn't present). This is the LOUD replacement
      for the old pass-through (which silently returned the wrong phase).
    - ``"both"`` → the whole dataset, returned UNCHANGED.

    Masking rule (per fly, broadcast over ``(id, time)`` via ``split_minute``)
    -------------------------------------------------------------------------
    - DD keeps ``time >= split_minute`` (or ``>= split_minute + 1440`` when
      ``discard_first_dd_day`` — drops the first DD calendar day).
    - LD keeps ``time < split_minute``.
    - Out-of-phase cells become **NaN** (§2a: NEVER 0). In-phase real ``0`` values
      are preserved as ``0``; true gaps (already NaN) stay NaN. ``split_minute``
      remains on the returned view as the lossless phase source-of-truth, so a
      caller can always re-distinguish "out-of-phase" from "true gap".

    Dtype note (§2b)
    ----------------
    ``activity`` is masked with :func:`xr.where`, which preserves its ``float32``
    dtype (the NaN fill stays float32 — no float64 upcast). Integer ``(id, time)``
    vars (e.g. ``moving``, ``sleep``) cannot hold NaN, so to mask them this VIEW
    upcasts them to float. That is transient (a returned view, never stored back to
    the NetCDF master) and acceptable; ``split_minute`` is the durable phase record.

    Parameters
    ----------
    ds : xr.Dataset
        Whole dataset on a relative-minute time axis. ``split_minute`` is derived
        if absent (requires ``first_DD_day`` + ``start_datetime``).
    phase : str
        ``"auto"`` (default), ``"DD"``, ``"LD"``, or ``"both"``.
    discard_first_dd_day : bool
        If True (DD phase only), also drop each fly's first DD calendar day
        (1440 minutes after its boundary).

    Returns
    -------
    (analysis_ds, phase_used) : tuple[xr.Dataset, str]
        The masked phase view (or the whole dataset for ``"both"``) and the phase
        that was actually applied (``"DD"``, ``"LD"``, or ``"both"``).
    """
    requested = phase.lower()
    has_boundary = ("split_minute" in ds.coords) or ("first_DD_day" in ds.coords)

    if requested == "auto":
        phase_used = "DD" if has_boundary else "both"
    elif requested in ("dd", "ld"):
        phase_used = requested.upper()
    elif requested == "both":
        phase_used = "both"
    else:
        raise ValueError(f"Unknown phase {phase!r}; expected 'auto', 'DD', 'LD', or 'both'.")

    if phase_used == "both":
        # Whole dataset, returned unchanged. Stamp provenance on a shallow copy so
        # the caller's dataset attrs are not mutated as a side effect.
        out = ds.copy()
        out.attrs["phase_used"] = "both"
        return out, "both"

    # If ``ds`` is ALREADY a single-phase partition, never re-derive the boundary
    # and re-mask it — that was a real foot-gun:
    # a physically-sliced, re-zeroed DD/LD object still carries the original
    # ``first_DD_day``, so re-deriving ``split_minute`` and masking the re-zeroed
    # axis silently dropped the first epoch (or emptied a mismatched partition).
    #   - already the requested phase  → return as-is (safe no-op; no data loss);
    #   - a DIFFERENT phase requested  → that epoch isn't present in this partition;
    #     fail LOUD rather than truncate/empty.
    # The WHOLE master is stamped ``phase='full'`` (not LD/DD) so it is never
    # guarded here and masks normally; a masked VIEW is stamped with its own phase,
    # so re-selecting the same phase is the idempotent no-op above.
    from clockwork.core.dataset_meta import dataset_phase as _dataset_phase

    _stamp = _dataset_phase(ds)
    if _stamp in ("LD", "DD"):
        if _stamp == phase_used:
            out = ds.copy()
            out.attrs["phase_used"] = phase_used
            return out, phase_used
        raise ValueError(
            f"select_phase: dataset is already the {_stamp} partition; cannot "
            f"select phase {phase_used!r} from it (that epoch is not present). "
            f"Pass the WHOLE unsplit dataset to select a phase, or request "
            f"{_stamp!r}."
        )

    # DD / LD requested but no boundary available → cannot derive; fall back to the
    # whole dataset (mirrors the legacy "no first_DD_day" behavior of _select_phase).
    if not has_boundary:
        print(
            f"  No boundary ('split_minute'/'first_DD_day') in dataset — "
            f"using full dataset instead of {phase_used}"
        )
        out = ds.copy()
        out.attrs["phase_used"] = "both"
        return out, "both"

    # Ensure the per-`id` boundary coordinate exists (derive on demand, idempotent).
    if "split_minute" not in ds.coords:
        ds = add_phase_metadata(ds)

    split_minute = ds["split_minute"]  # (id,) int32, broadcasts against (id, time)
    time = ds["time"]

    if phase_used == "DD":
        boundary = split_minute + 1440 if discard_first_dd_day else split_minute
        keep = time >= boundary
    else:  # "LD"
        keep = time < split_minute

    # Mask each (id, time) data_var to NaN where out of phase. In-phase values are
    # kept verbatim (real 0s stay 0; existing NaN gaps stay NaN). Done on one copy
    # of each array that keeps the array's memory layout (order="K"): the loader
    # builds these column-major, and both xr.where and a default copy rewrote the
    # whole grid into row-major order, ten times slower than a straight copy, on
    # every rerun of every phase-aware page.
    masked = ds.copy()
    out_of_phase = {}  # per (dim order, layout), so each mask is built once
    for var in ds.data_vars:
        da = ds[var]
        if "id" in da.dims and "time" in da.dims and da.ndim == 2:
            if np.issubdtype(da.dtype, np.floating):
                # float32 stays float32; float64 stays float64 (NaN fill is dtype-safe).
                values = da.values.copy(order="K")
            else:
                # Integer/bool vars can't hold NaN → upcast to float for the masked
                # VIEW only (transient; never written back to the master).
                values = da.values.astype(np.float64, order="K")
            # The mask in the same memory layout as the values, or writing
            # through it strides across the whole array. It is built directly in
            # that layout: row-major in the orientation the values are stored in,
            # transposed back to the variable's dim order if that is the reverse.
            layout = "F" if values.flags.f_contiguous and not values.flags.c_contiguous else "C"
            key = (da.dims, layout)
            if key not in out_of_phase:
                stored = da.dims if layout == "C" else da.dims[::-1]
                t_vals = time.values
                b_vals = boundary.values if phase_used == "DD" else split_minute.values
                if stored[0] == "time":
                    t_vals, b_vals = t_vals[:, None], b_vals[None, :]
                else:
                    t_vals, b_vals = t_vals[None, :], b_vals[:, None]
                oop = (t_vals < b_vals) if phase_used == "DD" else (t_vals >= b_vals)
                out_of_phase[key] = oop if layout == "C" else oop.T
            np.copyto(values, np.nan, where=out_of_phase[key])
            masked[var] = da.copy(data=values)
        elif "id" in da.dims and "time" in da.dims:
            # Anything with more than the two dims keeps the general path.
            if np.issubdtype(da.dtype, np.floating):
                m = xr.where(keep, da, np.nan).astype(da.dtype)
            else:
                m = xr.where(keep, da, np.nan)
            # xr.where may reorder dims when broadcasting; restore the original
            # dim order so downstream `.transpose('time','id')` callers are unaffected.
            masked[var] = m.transpose(*da.dims)

    masked.attrs["phase"] = phase_used
    masked.attrs["phase_used"] = phase_used
    masked.attrs["phase_discard_first_dd_day"] = int(discard_first_dd_day)
    return masked, phase_used


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Uniform phase API — per-function policy layer over the one selector
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# `select_phase` is the single masking MECHANISM (LD/DD/both). `resolve_phase`
# is the thin POLICY layer every analysis entry point calls: it resolves the
# per-function default for ``phase="auto"`` and rejects a phase the analysis does
# not accept (fail loud — e.g. a periodogram over combined LD+DD mixes entrained
# and free-running rhythms and must NOT silently compute). This keeps one
# selection mechanism while letting each analysis declare its own valid set and
# default at its call site.
#
# The canonical per-function default table (single source of truth for the
# documented defaults). Each value is (default_phase, allowed_phases).
# Defaults are small scientific decisions —
# kept explicit here, not buried in signatures.
PHASE_POLICY = {
    # Period / rhythm analyses → DD (free-running circadian period); reject
    # "both" (combining LD-entrained + DD free-running rhythms is meaningless).
    "lomb_scargle_analysis": ("DD", ("LD", "DD")),
    "wavelet_analysis": ("DD", ("LD", "DD")),
    "autocorrelation_analysis": ("DD", ("LD", "DD")),
    "sleep_cwt_analysis": ("DD", ("LD", "DD")),
    # (ultradian_rhythmicity_ls takes no phase — it runs on the already
    #  phase-selected sleep_cwt_* amplitude series, inheriting that phase.)
    # Sleep / activity → LD (the entrained day is the standard sleep reference);
    # "both" is allowed (total sleep across the whole continuous recording).
    "sleep_analysis": ("LD", ("LD", "DD", "both")),
    # Sleep deprivation is an LD-structured protocol (light/dark baseline +
    # recovery days). LD only — DD/both have no SD interpretation here.
    "compute_sd_analysis": ("LD", ("LD",)),
    "get_experiment_days": ("LD", ("LD", "DD", "both")),
    # Visualisation / continuity → both (the continuous LD+DD trace actograms
    # want); all three are valid views.
    "actogram": ("both", ("LD", "DD", "both")),
}

_PHASE_CANON = {"ld": "LD", "dd": "DD", "both": "both"}


def resolve_phase(
    ds, phase="auto", *, default, allowed, caller="analysis", discard_first_dd_day=False
):
    """Resolve ``phase`` against one analysis's policy, then apply :func:`select_phase`.

    This is the single per-function policy gate. It (1) resolves ``"auto"`` to the
    caller's ``default``, (2) validates the resolved phase against the caller's
    ``allowed`` set and raises a clear error if the analysis does not accept it
    (fail loud), and (3) delegates the actual masking to :func:`select_phase` — the
    one selection mechanism. No analysis re-implements slicing or default logic.

    Parameters
    ----------
    ds : xr.Dataset
        Whole dataset on a relative-minute time axis (carries ``split_minute`` or
        ``first_DD_day`` so a boundary is derivable for LD/DD).
    phase : str
        ``"auto"`` (use ``default``), ``"LD"``, ``"DD"``, or ``"both"`` (case-insensitive).
    default : str
        The phase used when ``phase="auto"`` — this analysis's documented default
        (see :data:`PHASE_POLICY`).
    allowed : tuple[str]
        The phases this analysis accepts. A request outside this set raises
        ``ValueError`` rather than silently computing on the wrong epoch.
    caller : str
        Name used in error messages (the analysis function).
    discard_first_dd_day : bool
        Forwarded to :func:`select_phase` (DD only).

    Returns
    -------
    (analysis_ds, phase_used) : tuple[xr.Dataset, str]
        The masked phase view (or the whole dataset for ``"both"``) and the phase
        actually applied.

    Raises
    ------
    ValueError
        If ``phase`` is unrecognised, or the resolved phase is not in ``allowed``.
    """
    req = (phase or "auto").lower()
    if req == "auto":
        resolved = _PHASE_CANON.get(default.lower())
        if resolved is None:
            raise ValueError(f"{caller}: invalid default phase {default!r}.")
    else:
        resolved = _PHASE_CANON.get(req)
        if resolved is None:
            raise ValueError(
                f"{caller}: unknown phase {phase!r} (expected 'auto', 'LD', 'DD', or 'both')."
            )

    allowed_canon = tuple(_PHASE_CANON.get(a.lower(), a) for a in allowed)
    if resolved not in allowed_canon:
        hint = ""
        if "both" not in allowed_canon and resolved == "both":
            hint = (
                " A periodogram over combined LD-entrained + DD free-running "
                "data mixes two rhythms; request 'LD' or 'DD' explicitly."
            )
        raise ValueError(
            f"{caller}: phase {resolved!r} is not valid for this analysis "
            f"(accepts {list(allowed_canon)}).{hint}"
        )

    return select_phase(ds, phase=resolved, discard_first_dd_day=discard_first_dd_day)


def split_xarray_dataset(ds, phase="LD", discard_first_dd_day=False, gap_threshold_minutes=60):
    """
    Split a curated xarray Dataset into LD or DD phase.

    Designed to be called AFTER curate_dead_animals() so that dead-fly
    detection uses the complete recording.  Uses the per-fly
    ``start_datetime`` and ``first_DD_day`` coordinates already stored
    in the dataset to compute the split point in relative-minute time.

    After slicing to the requested phase, detects large gaps (≥
    *gap_threshold_minutes* of consecutive NaN) per fly and keeps only
    the longest continuous segment for each fly.  This prevents
    phase-discontinuous data from corrupting autocorrelation and CWT
    analyses while preserving the maximum amount of usable data.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with relative-integer-minute time axis and per-fly
        ``start_datetime`` / ``first_DD_day`` coordinates.
    phase : str
        ``"LD"`` to keep light-dark data, ``"DD"`` for constant darkness,
        or ``"both"`` to return the dataset unchanged.
    discard_first_dd_day : bool
        If True and phase includes DD, remove the first 1440 minutes
        (one calendar day) of DD data per fly.
    gap_threshold_minutes : float
        Minimum consecutive-NaN duration (minutes) to treat as a real
        gap.  Set to 0 to disable gap detection.

    Returns
    -------
    xr.Dataset
        Subset of the input with time re-normalised to start at 0 and
        each fly trimmed to its longest continuous segment.
    """
    if phase.lower() == "both" and not discard_first_dd_day:
        return ds

    if "first_DD_day" not in ds.coords:
        raise ValueError("Dataset has no 'first_DD_day' coordinate — cannot split LD/DD.")

    is_relative = ds.attrs.get("time_is_relative_minutes", 0) == 1

    # --- compute per-fly split point in the dataset's time units ----------
    if is_relative:
        start_dts = ds["start_datetime"].values.astype("datetime64[s]")
        dd_dts = ds["first_DD_day"].values.astype("datetime64[s]")
        split_points = ((dd_dts - start_dts) / np.timedelta64(1, "s") / 60.0).tolist()
    else:
        split_points = [pd.Timestamp(v) for v in ds["first_DD_day"].values]

    unique_splits = sorted(set(split_points))
    time = ds["time"]

    # --- select time slices using xarray boolean indexing -----------------
    if len(unique_splits) == 1:
        # Common case: all flies share the same split point
        sp = unique_splits[0]

        if phase.upper() == "LD":
            result = ds.sel(time=time < sp)
        elif phase.upper() == "DD":
            if is_relative:
                dd_start = sp + 1440 if discard_first_dd_day else sp
            else:
                dd_start = sp + pd.Timedelta(days=1) if discard_first_dd_day else sp
            result = ds.sel(time=time >= dd_start)
        else:  # "both" with discard_first_dd_day
            if is_relative:
                dd_end = sp + 1440
            else:
                dd_end = sp + pd.Timedelta(days=1)
            result = ds.sel(time=(time < sp) | (time >= dd_end))
    else:
        # Different per-fly split points: use conservative global bounds
        min_sp = min(split_points)
        max_sp = max(split_points)

        if phase.upper() == "LD":
            result = ds.sel(time=time < min_sp)
        elif phase.upper() == "DD":
            if is_relative:
                dd_start = max_sp + 1440 if discard_first_dd_day else max_sp
            else:
                dd_start = max_sp + pd.Timedelta(days=1) if discard_first_dd_day else max_sp
            result = ds.sel(time=time >= dd_start)
        else:  # "both" with discard_first_dd_day
            if is_relative:
                discard_end = max_sp + 1440
            else:
                discard_end = max_sp + pd.Timedelta(days=1)
            result = ds.sel(time=(time < min_sp) | (time >= discard_end))

    # --- re-normalise time to start at 0 ----------------------------------
    if is_relative and len(result["time"]) > 0:
        new_origin = int(result["time"].values[0])
        if new_origin != 0:
            result = result.assign_coords(time=result["time"].values - new_origin)

    # --- per-fly longest-segment selection -----------------------------------
    segment_info = None
    if gap_threshold_minutes > 0 and len(result["time"]) > 0:
        result, segment_info = _select_longest_segments(
            result, gap_threshold_minutes=gap_threshold_minutes
        )
        # Re-normalise time again after trimming
        if is_relative and len(result["time"]) > 0:
            new_origin2 = int(result["time"].values[0])
            if new_origin2 != 0:
                result = result.assign_coords(time=result["time"].values - new_origin2)

        # Print summary
        if segment_info:
            durs = [s["segment_duration_days"] for s in segment_info]
            orig_durs = [s["original_duration_days"] for s in segment_info]
            n_trimmed = sum(1 for s, o in zip(durs, orig_durs) if s < o)
            if n_trimmed > 0:
                print(
                    f"\n  Gap detection (threshold={gap_threshold_minutes} min): "
                    f"{n_trimmed}/{len(durs)} flies trimmed to longest segment"
                )
                print(
                    f"  Segment durations — min: {min(durs):.1f}d, "
                    f"avg: {np.mean(durs):.1f}d, max: {max(durs):.1f}d"
                )

    # Record what was done. `phase` and `split_applied` are the canonical attrs
    # (see core/dataset_meta.py). The legacy `split_phase` alias is deliberately
    # NOT written any more: it duplicated `phase` on every new file while the
    # readers already fall back to it, so writing it only grew the set of files
    # carrying two sources of truth. dataset_meta still READS it, for `.nc`
    # files saved before this change — see the note in its module docstring.
    result.attrs["phase"] = phase
    result.attrs["split_applied"] = True
    result.attrs["split_discard_first_dd_day"] = int(discard_first_dd_day)
    result.attrs["gap_threshold_minutes"] = gap_threshold_minutes
    if segment_info:
        result.attrs["segment_info"] = str(segment_info)

    return result


# int8 state masks that use -1 as the "missing / no measurement" sentinel (§2a):
# a -1 means no measurement existed and MUST be excluded from means/sums — never
# averaged in as if it were data (that fabricates negative "sleep" in ZT bins that
# overlap a gap). Real 0 (measured, not asleep/not moving) is kept.
MASK_MISSING_SENTINEL = -1
MASK_VARS_WITH_MISSING_SENTINEL = frozenset(
    {
        "moving",
        "sleep",
        "sleep_short",
        "sleep_intermediate",
        "sleep_long",
    }
)


def get_zt_binned_dataframe(
    ds: xr.Dataset, value_col: str = "activity", bin_size_minutes: int = 30, bin_function="mean"
) -> pd.DataFrame:
    """
    Bin per-fly data by Zeitgeber Time (ZT) using each fly's individual start time.

    ZT is the time elapsed since that fly's lights-on (start_datetime), wrapped
    modulo 24 hours.  Bins are [0, bin_size), [bin_size, 2*bin_size), …, [1440-bin_size, 1440).

    The original dataset is NOT modified.

    Parameters
    ----------
    ds : xr.Dataset
        Must contain the requested variable and 'start_datetime'/'stop_datetime' coords.
    value_col : str
        Variable to bin (e.g., 'activity', 'sleep').
    bin_size_minutes : int
        Width of each ZT bin in minutes (default 30).
    bin_function : str
        Aggregation function: 'mean' or 'sum'.

    Returns
    -------
    pd.DataFrame
        Columns: 'id', 'zt_bin_minute', value_col.
        One row per (fly, ZT bin).
    """
    if value_col not in ds.data_vars:
        raise ValueError(f"Variable '{value_col}' not found in the dataset.")
    if "start_datetime" not in ds.coords or "stop_datetime" not in ds.coords:
        raise ValueError("Dataset must have 'start_datetime' and 'stop_datetime' as coordinates.")

    if bin_function not in ("mean", "sum"):
        raise ValueError(f"Invalid bin function: {bin_function!r}. Use 'mean' or 'sum'.")

    fly_ids = ds["id"].values
    zt_minute_bins = np.arange(0, 1440 + bin_size_minutes, bin_size_minutes)
    zt_bin_labels = zt_minute_bins[:-1]  # bin starts: 0, 30, 60, …
    n_bins = len(zt_bin_labels)

    time_vals = ds["time"].values
    is_relative = np.issubdtype(time_vals.dtype, np.integer)

    # Compute ZT minute for every timepoint (shared across all flies in relative mode)
    if is_relative:
        zt_minutes = time_vals.astype(float) % 1440
    else:
        # Absolute time: ZT is relative to each fly's start_datetime, but all flies
        # in the same experiment typically share the same start. Use first fly's start
        # as reference (same as relative mode offset).
        ref_start = pd.to_datetime(ds["start_datetime"].values[0])
        zt_minutes = ((pd.to_datetime(time_vals) - ref_start).total_seconds() / 60) % 1440

    bin_idx = np.clip(np.digitize(zt_minutes, zt_minute_bins) - 1, 0, n_bins - 1)

    # Full data array: (time, n_flies). Left in its stored dtype; each bin's rows
    # are converted to float as they are taken below.
    data_2d = ds[value_col].transpose("time", "id").values

    # For the int8 state masks, -1 is the missing sentinel (§2a) — exclude it from
    # the per-bin aggregate exactly as NaN is excluded, so a bin overlapping a gap
    # reports the fraction over MEASURED minutes (never a negative fabricated value).
    drop_sentinel = value_col in MASK_VARS_WITH_MISSING_SENTINEL

    def _scalar_id(fly_id):
        """Normalize a fly id to a plain scalar."""
        if isinstance(fly_id, np.ndarray):
            return fly_id.item() if fly_id.ndim == 0 else fly_id[0]
        if hasattr(fly_id, "item"):
            return fly_id.item()
        return fly_id

    ids = [_scalar_id(f) for f in fly_ids]
    if not ids:
        print("Warning: No data was binned for any fly within their specified active periods.")
        return pd.DataFrame(columns=["id", "zt_bin_minute", value_col])

    # Bin across all flies at once: one pass per ZT bin over every fly's column,
    # rather than one pass per bin PER FLY. The bin assignment is shared by all
    # flies, so each bin is a block of rows. A bin with no valid minute stays NaN.
    binned = np.full((n_bins, len(ids)), np.nan)
    for b in range(n_bins):
        vals = data_2d[bin_idx == b].astype(float)
        valid = ~np.isnan(vals)
        if drop_sentinel:
            valid &= vals != MASK_MISSING_SENTINEL  # -1 = missing (§2a)
        count = valid.sum(axis=0)
        total = np.where(valid, vals, 0.0).sum(axis=0)
        has_data = count > 0
        agg = total / np.where(has_data, count, 1) if bin_function == "mean" else total
        binned[b, has_data] = agg[has_data]

    # Rows are fly-major (every bin of the first fly, then the next), as before.
    return pd.DataFrame(
        {
            "id": np.repeat(np.array(ids, dtype=object), n_bins),
            "zt_bin_minute": np.tile(zt_bin_labels, len(ids)),
            value_col: binned.T.ravel(),
        }
    )


# --- ZT bin -> plotted x-coordinate convention (single source of truth) ---------
# A ZT bin spans [zt_bin_minute, zt_bin_minute + bin_size).  Every daily-profile line
# plot and its matching export places the bin's single marker at the bin's CLOSING
# edge (offset fraction 1.0), NOT its center.  Rationale, verified against the LD
# activity profile: the evening anticipation peak crests in the last half-hour before
# lights-off — the [11.5h, 12.0h) bin — so the closing-edge label lands that peak
# exactly on the ZT12 gridline (center put it at 11.75; left edge at 11.5).  The
# morning startle is reactive (just after lights-on, in [0, 0.5h)); the closing edge
# places it at ZT0.5 — the deliberate tradeoff of prioritising ZT12 alignment.
#
# This is a DISPLAY convention ONLY.  Day/Night partitioning must use the bin's actual
# content (which side of ZT12 = 720 min the bin's data lies), never this label — see
# plotting.per_fly_summary_table.  Change the fraction here to shift every profile plot
# AND its export together (0.0 = left edge / bin start, 0.5 = center, 1.0 = closing).
ZT_LABEL_OFFSET_FRACTION = 1.0


def zt_bin_to_hours(zt_bin_minute, bin_size_minutes):
    """Convert a ZT bin-start (minutes) to its plotted x-coordinate in hours.

    Applies the shared closing-edge convention (:data:`ZT_LABEL_OFFSET_FRACTION`) so
    the daily profile's evening peak aligns to ZT12.  Accepts a scalar, numpy array,
    or pandas Series/Index and returns the same shape, in hours.
    """
    return (zt_bin_minute + ZT_LABEL_OFFSET_FRACTION * bin_size_minutes) / 60.0


def dd_record_days(ds):
    """Per-fly valid-data span in days (robust, aligned to id). Used to report which
    flies the floor excludes; the kernel enforces the floor on the longest analysable
    block (equal to this span for a gap-free record)."""
    # Every fly at once: its first and last non-NaN minute bound the span. (A
    # per-fly .sel().dropna() did the same one fly at a time, on every rerun.)
    t = ds["time"].values
    if len(t) == 0:
        return {str(fid): 0.0 for fid in ds["id"].values}
    valid = ~np.isnan(ds["activity"].transpose("time", "id").values)
    n_valid = valid.sum(axis=0)
    first = valid.argmax(axis=0)
    last = len(t) - 1 - valid[::-1].argmax(axis=0)
    if np.issubdtype(t.dtype, np.datetime64):
        spans = (t[last] - t[first]) / np.timedelta64(1, "D")
    else:
        spans = (t[last].astype(float) - t[first].astype(float)) / 1440.0
    spans = np.where(n_valid >= 2, spans, 0.0)
    return {str(fid): float(span) for fid, span in zip(ds["id"].values, spans)}
